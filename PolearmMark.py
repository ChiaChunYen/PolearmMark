# -*- coding: utf-8 -*-
APP_REVISION = 'v1'
import sys, os, cv2
import copy
import csv
import io
import math
import tempfile
import numpy as np
try:
    from PyQt5 import QtWidgets, QtGui, QtCore
except ImportError as exc:
    raise SystemExit('PyQt5 is required. Install dependencies with:\n'
                     'python -m pip install PyQt5 opencv-python Pillow numpy') from exc
from PIL import Image, ImageDraw, ImageFont
POLEARM_KPT_NAMES = ["tip", "head_end", "grip", "grip2"]
POLEARM_KPT_NAMES_ZH = ['Tip', 'Head end', 'Front grip', 'Rear grip']
NUM_POLEARM_KPT = len(POLEARM_KPT_NAMES)

# Four annotation levels: k -> output folder / dataset name
POLEARM_LEVELS = {1: "k1_tip", 2: "k2_head", 3: "k3_grip", 4: "k4_full"}
POLEARM_CLASS_ID = 0

# ---- Bounding-box parameters (pixels) ----
TIP_BOX_DEFAULT = 32
TIP_BOX_MIN, TIP_BOX_MAX = 24, 64
HEAD_PAD_RATIO, HEAD_PAD_MIN = 0.25, 6
FULL_PAD_RATIO, FULL_PAD_MIN = 0.08, 8
MIN_BOX_SIDE = 16

POLEARM_CSV_HEADER = ["Frame", "PolearmID",
                    "TipV", "TipX", "TipY",
                    "HeadEndV", "HeadEndX", "HeadEndY",
                    "GripV", "GripX", "GripY",
                    "Grip2V", "Grip2X", "Grip2Y"]

# Visibility codes (COCO / YOLO convention)
V_HIDDEN, V_ESTIMATED, V_VISIBLE = 0, 1, 2
V_UNLABELED = -1  # CSV only: this point has not yet been annotated (not v=0)


def get_img_size(img_path, default=(1280, 720)):
    """Retain the shared helper; GUI coordinate calculations use the actual frame dimensions."""
    try:
        with Image.open(img_path) as im:
            return im.size
    except (OSError, ValueError):
        return default


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _clip_box(x1, y1, x2, y2, img_w, img_h):
    return (max(0.0, x1), max(0.0, y1), min(img_w - 1.0, x2), min(img_h - 1.0, y2))


def kpt_v(p):
    """Point visibility: None -> 0; legacy (x, y) -> 2; (x, y, v) -> v."""
    if p is None:
        return V_HIDDEN
    return int(p[2]) if len(p) > 2 else V_VISIBLE


def polearm_bbox(polearm, k, img_w, img_h):
    """Return level-k bbox (x1, y1, x2, y2) in pixels; return None if its first k points are absent, or k1 lacks a tip."""
    polearm = list(polearm or [])
    tip = polearm[0] if polearm else None
    head = polearm[1] if len(polearm) > 1 else None
    pts = [p for p in polearm[:k] if p is not None]
    if not pts or (k == 1 and tip is None):
        return None

    if len(pts) == 1:
        # k1, or a single remaining point in k2-k4: use a square; a tip-centered box scales with head length.
        c = pts[0]
        side = TIP_BOX_DEFAULT
        if c is tip and head is not None:
            side = min(TIP_BOX_MAX, max(TIP_BOX_MIN, _dist(tip, head)))
        half = side / 2
        return _clip_box(c[0] - half, c[1] - half, c[0] + half, c[1] + half, img_w, img_h)

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
    if k == 2:
        pad = max(HEAD_PAD_RATIO * _dist(pts[0], pts[1]), HEAD_PAD_MIN)
    else:
        pad = max(FULL_PAD_RATIO * max(x2 - x1, y2 - y1), FULL_PAD_MIN)
    x1, y1, x2, y2 = x1 - pad, y1 - pad, x2 + pad, y2 + pad

    # Enforce a minimum side length for nearly horizontal or vertical polearms.
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    hw = max(x2 - x1, MIN_BOX_SIDE) / 2
    hh = max(y2 - y1, MIN_BOX_SIDE) / 2
    return _clip_box(cx - hw, cy - hh, cx + hw, cy + hh, img_w, img_h)


def polearm_yolo_line(polearm, k, img_w, img_h):
    """One polearm -> one YOLO pose row: cls xc yc w h (x y v)*k; return None when no bbox exists."""
    box = polearm_bbox(polearm, k, img_w, img_h)
    if box is None:
        return None
    x1, y1, x2, y2 = box
    parts = [str(POLEARM_CLASS_ID),
             f"{(x1 + x2) / 2 / img_w:.6f}", f"{(y1 + y2) / 2 / img_h:.6f}",
             f"{(x2 - x1) / img_w:.6f}", f"{(y2 - y1) / img_h:.6f}"]
    for i in range(k):
        p = polearm[i] if i < len(polearm) else None
        if p is None:
            parts += ["0.000000", "0.000000", "0"]
        else:
            parts += [f"{p[0] / img_w:.6f}", f"{p[1] / img_h:.6f}", str(kpt_v(p))]
    return " ".join(parts)


# --------------------------------------------------------------------------
#   CSV: one row per polearm; an annotated frame with no polearm uses a row with PolearmID=-1.
#   V: 0 = skipped, 1 = estimated, 2 = visible, -1 = unfinished (legacy 3-point CSV: 1 = visible).
# --------------------------------------------------------------------------
def save_polearm_csv(path, polearms_by_frame):
    """Keep the original CSV fields; replace via a temporary file instead of truncating an existing file."""
    _write_files({path: _polearm_csv_bytes(polearms_by_frame)})


def is_legacy_polearm_csv(path):
    """Legacy three-point CSV: no rear-grip field and visibility codes limited to 0/1."""
    with open(path, "r", newline="", encoding="utf-8") as f:
        header = next(csv.reader(f), [])
    return (len(header) - 2) // 3 < NUM_POLEARM_KPT


def load_polearm_csv(path):
    """Read four-point or legacy three-point CSV; V=-1 means unfinished, not v=0."""
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, 'r', newline='', encoding='utf-8-sig') as f:
        rows = csv.reader(f)
        header = next(rows, [])
        if not header or header[:2] != ['Frame', 'PolearmID']:
            raise ValueError(f'Invalid polearm CSV header: {path}')
        count = (len(header) - 2) // 3
        if count not in (3, 4) or len(header) != 2 + 3 * count:
            raise ValueError(f'polearm CSV must use the original three- or four-point format: {path}')
        seen = set()
        for rowno, row in enumerate(rows, 2):
            if not row or not any(v.strip() for v in row):
                continue
            try:
                if len(row) != len(header):
                    raise ValueError('Incorrect number of columns')
                frame, sid = (int(row[0]), int(row[1]))
                if frame < 0 or (frame, sid) in seen:
                    raise ValueError('Invalid or duplicate frame / polearm index')
                seen.add((frame, sid))
                polearms = out.setdefault(frame, [])
                if sid == -1:
                    continue                 # Preserve the existing empty-frame representation without inferring how it was confirmed.
                if sid != len(polearms):
                    raise ValueError('PolearmID must be consecutive starting at 0')
                polearm = []
                unfinished = False
                for i in range(count):
                    v = int(row[2 + 3*i])
                    x, y = float(row[3 + 3*i]), float(row[4 + 3*i])
                    if v not in (-1, 0, 1, 2) or not (math.isfinite(x) and math.isfinite(y)):
                        raise ValueError('Invalid visibility value or coordinates')
                    if v == V_UNLABELED:
                        unfinished = True
                        continue
                    if unfinished:
                        raise ValueError('An annotated point follows an unfinished slot; this cannot be represented in the existing sequential format')
                    if count == 3 and v > 0:
                        v = V_VISIBLE
                    x = int(x) if x.is_integer() else x
                    y = int(y) if y.is_integer() else y
                    polearm.append((x, y, v) if v > 0 else None)
                polearms.append(polearm)
            except (ValueError, IndexError) as exc:
                raise ValueError(f'{path}: row {rowno}: {exc}') from exc
    return out


def _polearm_csv_bytes(polearms_by_frame):
    """Preserve the original header, column order, and integer visibility codes."""
    stream = io.StringIO(newline='')
    writer = csv.writer(stream)
    writer.writerow(POLEARM_CSV_HEADER)
    for fidx in sorted(polearms_by_frame):
        polearms = polearms_by_frame[fidx]
        if not polearms:
            writer.writerow([fidx, -1] + [0] * (3 * NUM_POLEARM_KPT))
        for sid, polearm in enumerate(polearms):
            row = [fidx, sid]
            for i in range(NUM_POLEARM_KPT):
                if i >= len(polearm):
                    row.extend([V_UNLABELED, 0, 0])
                else:
                    p = polearm[i]
                    row.extend([0, 0, 0] if p is None else [kpt_v(p), p[0], p[1]])
            writer.writerow(row)
    return stream.getvalue().encode('utf-8')


def _write_files(updates):
    """Stage new data and old-file copies, then replace; roll back caught failures. None removes an old file.

    No new data directory or master-file format is introduced. Clean up temporary files after success; power-loss or process-kill recovery is not guaranteed.
    If rollback also fails, retain .pose-* copies and include their paths in the error; do not report success.
    """
    updates = {os.path.abspath(p): data for p, data in updates.items()}
    staged, backups, committed, keep = {}, {}, [], set()

    def stage(path, data):
        parent = os.path.dirname(path)
        os.makedirs(parent, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix='.pose-', suffix='.tmp', dir=parent)
        try:
            with os.fdopen(fd, 'wb') as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            return name
        except Exception:
            if os.path.exists(name):
                os.unlink(name)
            raise

    try:
        for path, data in updates.items():
            backups[path] = None
            if os.path.exists(path):
                with open(path, 'rb') as f:
                    backups[path] = stage(path, f.read())
            if data is not None:
                staged[path] = stage(path, data)
        for path, data in updates.items():
            if data is None:
                if os.path.exists(path):
                    os.unlink(path)
            else:
                os.replace(staged[path], path)
            committed.append(path)
    except Exception as exc:
        failures = []
        for path in reversed(committed):
            try:
                if backups[path] is not None:
                    os.replace(backups[path], path)
                elif os.path.exists(path):
                    os.unlink(path)
            except Exception as rollback_error:
                if backups[path]:
                    keep.add(backups[path])
                failures.append(f'{path}: {rollback_error}; backup={backups[path]}')
        detail = '\nRollback is incomplete. Preserve the following files:\n' + '\n'.join(failures) if failures else ''
        raise OSError(f'Write failed; save was not completed: {exc}{detail}') from exc
    finally:
        for name in list(staged.values()) + list(backups.values()):
            if name and name not in keep and os.path.exists(name):
                try:
                    os.unlink(name)
                except OSError:
                    pass


def _read_pose_file(path, width, height):
    """Return [(17 xy coordinates, 17 visibility values), ...]; round original integer points to avoid truncation drift."""
    result = []
    if not os.path.exists(path):
        return result
    with open(path, encoding='utf-8-sig') as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 5 + 3 * 17:
                raise ValueError(f'{path}: row {number} is not a 17-keypoint YOLO pose record')
            if int(fields[0]) != CLASS_ID:
                raise ValueError(f'{path}: row {number} does not use this tool\'s class ID {CLASS_ID}')
            pts, visibility = [], []
            for i in range(17):
                xn, yn, vf = map(float, fields[5 + 3*i:8 + 3*i])
                if not all(map(math.isfinite, (xn, yn, vf))) or vf not in (0, 1, 2):
                    raise ValueError(f'{path}: row {number} has invalid coordinates or visibility')
                if not (0 <= xn <= 1 and 0 <= yn <= 1):
                    raise ValueError(f'{path}: row {number} has coordinates outside [0, 1]')
                # Manual input uses integer original-image coordinates; keep six-decimal output fields.
                pts.append((min(width-1, int(round(xn*width))),
                            min(height-1, int(round(yn*height)))))
                visibility.append(int(vf))
            result.append((pts, visibility))
    return result


# ================== Basic settings ==================
IMAGE_DIR = "data/images"   # Annotated frames are saved here as .jpg files.
LABEL_DIR = "data/labels"   # Combined YOLO pose labels for both people.
LABEL_DIR_R = "data/labels_R" # First person: annotated as the red competitor.
LABEL_DIR_B = "data/labels_B" # Second person: annotated as the blue competitor.
GUN_LABEL_DIR = "data/gun_labels" # polearm annotations.
POLEARM_CSV_DIR = os.path.join(GUN_LABEL_DIR, "polearm4")  # Four-point polearm CSV files.
LEGACY_POLEARM_CSV_DIR = os.path.join(GUN_LABEL_DIR, "polearm3")  # Legacy three-point CSV files (read-only).
POLEARM_LABEL_DIR = "data/polearm_labels"  # Four YOLO pose outputs: k1_tip / k2_head / k3_grip / k4_full.
VIDEO_DIR = "data/videos"   # Default folder for the video selection dialog.
CLASS_ID = 0                # YOLO class ID (use 0 for a single-class dataset).
HIT_AREA_DIR = "data/hit_area"

# ====== Hit-region labels ======

#   0: No hit
#   1: Head
#   2: Torso
#   3: Limbs


# Keypoint names (the 17 YOLOv8 pose keypoints).
KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle"
]

# Human-readable display names in the same order as KEYPOINT_NAMES.
KEYPOINT_NAMES_ZH = [
    'Nose',       # nose
    'Left eye',       # left_eye
    'Right eye',       # right_eye
    'Left ear',       # left_ear
    'Right ear',       # right_ear
    'Left shoulder',       # left_shoulder
    'Right shoulder',       # right_shoulder
    'Left elbow',     # left_elbow
    'Right elbow',     # right_elbow
    'Left wrist',     # left_wrist
    'Right wrist',     # right_wrist
    'Left hip',       # left_hip
    'Right hip',       # right_hip
    'Left knee',       # left_knee
    'Right knee',       # right_knee
    'Left ankle',     # left_ankle
    'Right ankle',     # right_ankle
]

# Skeleton edges indexed by KEYPOINT_NAMES.
SKELETON_EDGES = [
    (0, 1),  # nose - left_eye
    (0, 2),  # nose - right_eye
    (1, 3),  # left_eye - left_ear
    (2, 4),  # right_eye - right_ear

    (5, 6),  # left_shoulder - right_shoulder
    (5, 7),  # left_shoulder - left_elbow
    (7, 9),  # left_elbow - left_wrist
    (6, 8),  # right_shoulder - right_elbow
    (8, 10), # right_elbow - right_wrist

    (11, 12), # left_hip - right_hip
    (5, 11),  # left_shoulder - left_hip
    (6, 12),  # right_shoulder - right_hip

    (11, 13), # left_hip - left_knee
    (13, 15), # left_knee - left_ankle
    (12, 14), # right_hip - right_knee
    (14, 16), # right_knee - right_ankle
]


def _responsive_ui_scale(width, height):
    """Scale from logical window dimensions; never multiply by devicePixelRatio again.

    1280 x 720 is the reference client size. Smaller windows keep a readable
    minimum; the help area scrolls instead of making text arbitrarily tiny.
    """
    return max(0.90, min(2.50, min(max(1, width) / 1280.0,
                                   max(1, height) / 720.0)))


def _responsive_sidebar_width(window_width):
    """Bound the reference panel, not the canvas, in Qt logical pixels.

    Long instructions are allowed to wrap. They never participate in the
    sidebar width calculation. Qt applies monitor DPI scaling separately.
    """
    return max(220, min(300, int(round(max(1, window_width) * 0.16))))


# =========================================================
#                Right-side image display and annotation area
#                (shared video/folder drawing implementation)
# =========================================================


# -----------------------------------------------------------------------------
# Shared annotation backend. All paths are relative to the active data directory.
# Existing images are read-only. New video frames are added only on an annotation save.
# -----------------------------------------------------------------------------
from pathlib import Path
from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import re

_IMAGE_PATTERN = re.compile(r'^(?P<video>.+)_f(?P<frame>\d+)$')
_IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def _optional_bytes(path):
    path = Path(path)
    return path.read_bytes() if path.exists() else None


def _decode_image(raw, path):
    if not raw:
        raise ValueError(f'Image is missing or empty: {path}')
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or not image.size:
        raise ValueError(f'Cannot decode the saved frame: {path}')
    return image


def resolve_data_folder(selected):
    """Accept data/, data/images/, or a project folder containing data/images/."""
    selected = Path(selected).expanduser().resolve()
    if not selected.is_dir():
        raise ValueError('Choose an existing folder.')
    if (selected / 'images').is_dir():
        return selected
    if selected.name.lower() == 'images':
        return selected.parent
    if (selected / 'data' / 'images').is_dir():
        return selected / 'data'
    raise ValueError('Choose the data folder, its images subfolder, or the project folder containing data/images.\n'
                     'The existing images, labels, gun_labels and polearm_labels layout is required.')


@dataclass(frozen=True)
class ImageEntry:
    image_path: Path
    video: str
    frame: int

    @property
    def stem(self):
        return self.image_path.stem


def scan_images(root, allow_empty=False):
    entries, ignored, seen = [], [], set()
    directory = Path(root) / 'images'
    if not directory.exists() and allow_empty:
        return entries, ignored
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in _IMAGE_EXTENSIONS:
            continue
        match = _IMAGE_PATTERN.fullmatch(path.stem)
        if not match:
            ignored.append(path.name)
            continue
        video, index = match.group('video'), int(match.group('frame'))
        identity = (video, index)
        if identity in seen:
            raise ValueError(f'More than one saved image has the same video/frame identity: {video}, {index}.\n'
                             'Keep a single image for each video/frame before editing.')
        seen.add(identity)
        entries.append(ImageEntry(path.resolve(), video, index))
    entries.sort(key=lambda item: (item.video.casefold(), item.video, item.frame))
    if not entries and not allow_empty:
        raise ValueError('No saved frames were found. Expected images such as match01_f000123.jpg in images/.')
    return entries, ignored


def _pose_slots(root, entry, width, height):
    """Preserve P0/P1 using existing split files; do not silently ignore conflicts."""
    name = entry.stem + '.txt'
    combined = Path(root) / 'labels' / name
    split_paths = [Path(root) / folder / name for folder in ('labels_R', 'labels_B')]
    rows = _read_pose_file(str(combined), width, height)
    split = [_read_pose_file(str(p), width, height) for p in split_paths]
    if any(len(items) > 1 for items in split):
        raise ValueError(f'{name}: each R/B split file must contain at most one person.')
    slots = [None, None]
    if not combined.exists():
        for pid, items in enumerate(split):
            if items:
                slots[pid] = items[0]
    else:
        remaining = list(rows)
        for pid, items in enumerate(split):
            if not items:
                continue
            if items[0] not in remaining:
                raise ValueError(f'{split_paths[pid]} does not match the combined pose file.\n'
                                 'Resolve the conflicting files before saving; no annotation was overwritten.')
            slots[pid] = items[0]
            remaining.remove(items[0])
        for row in remaining:
            if None in slots:
                slots[slots.index(None)] = row
            else:
                slots.append(row)
    while len(slots) > 1 and slots[-1] is None:
        slots.pop()
    return ([row[0] if row else [] for row in slots],
            [row[1] if row else [] for row in slots])


def _read_k4(path, width, height):
    """Recover complete four-slot polearm records only; shorter k1-k3 files are not full geometry."""
    out = []
    for number, line in enumerate(Path(path).read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        values = line.split()
        if len(values) != 17 or values[0] != str(POLEARM_CLASS_ID):
            raise ValueError(f'{path}: row {number} is not a four-keypoint polearm record.')
        polearm = []
        for k in range(4):
            x, y, v = map(float, values[5 + 3*k:8 + 3*k])
            if not all(map(math.isfinite, (x, y, v))) or not (0 <= x <= 1 and 0 <= y <= 1) or v not in (0, 1, 2):
                raise ValueError(f'{path}: invalid coordinates or visibility on row {number}.')
            polearm.append(None if v == 0 else (min(width-1, int(round(x*width))),
                                              min(height-1, int(round(y*height))), int(v)))
        if not any(point is not None for point in polearm):
            raise ValueError(f'{path}: a polearm row contains no localized points.')
        out.append(polearm)
    return out


def _pose_bytes(instances, visibility, width, height):
    by_pid = {}
    if len(instances) != len(visibility):
        raise ValueError('Body points and visibility lists have different lengths.')
    for pid, (points, flags) in enumerate(zip(instances, visibility)):
        if not points:
            if flags:
                raise ValueError(f'P{pid} has flags without points.')
            continue
        if len(points) != 17 or len(flags) != 17:
            raise ValueError(f'P{pid} has {len(points)} / 17 points. Complete or clear this person before saving.')
        if any(v not in (0, 1, 2) for v in flags) or not any(flags):
            raise ValueError(f'P{pid} has invalid visibility or no localized points.')
        if any(not (math.isfinite(x) and math.isfinite(y) and 0 <= x < width and 0 <= y < height)
               for x, y in points):
            raise ValueError(f'P{pid} has invalid or out-of-image coordinates.')
        valid = [point for point, flag in zip(points, flags) if flag > 0]
        xs, ys = zip(*valid)
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        pad = int(0.05 * max(x1-x0, y1-y0))
        x0, x1 = max(0, x0-pad), min(width-1, x1+pad)
        y0, y1 = max(0, y0-pad), min(height-1, y1+pad)
        parts = [str(CLASS_ID), f'{(x0+x1)/2/width:.6f}', f'{(y0+y1)/2/height:.6f}',
                 f'{(x1-x0)/width:.6f}', f'{(y1-y0)/height:.6f}']
        for (x, y), v in zip(points, flags):
            parts.extend([f'{x/width:.6f}', f'{y/height:.6f}', str(v)])
        by_pid[pid] = ' '.join(parts)
    encode = lambda rows: ''.join(row + '\n' for row in rows).encode('utf-8')
    return (encode(by_pid.values()) if by_pid else None,
            encode([by_pid[0]]) if 0 in by_pid else None,
            encode([by_pid[1]]) if 1 in by_pid else None)


def _validate_polearms(polearms, width, height):
    for sid, polearm in enumerate(polearms):
        if len(polearm) != 4:
            raise ValueError(f'S{sid} has {len(polearm)} / 4 point entries. Complete it or explicitly skip with X.')
        if not any(point is not None for point in polearm):
            raise ValueError(f'S{sid} contains only skipped points. Delete this empty polearm before saving.')
        for p in polearm:
            if p is not None and (kpt_v(p) not in (1, 2) or not
                    (math.isfinite(p[0]) and math.isfinite(p[1]) and 0 <= p[0] < width and 0 <= p[1] < height)):
                raise ValueError(f'S{sid} has invalid coordinates or visibility.')


def _replace_csv_frame(raw, frame, polearms):
    """Replace only one frame's CSV rows; retain other rows' bytes and original order."""
    new_rows = _polearm_csv_bytes({frame: polearms}).splitlines(keepends=True)[1:] if polearms else []
    if raw is None:
        return _polearm_csv_bytes({frame: polearms} if polearms else {})
    lines = raw.splitlines(keepends=True)
    if not lines:
        raise ValueError('Cannot update an empty or invalid CSV.')
    header = next(csv.reader([lines[0].decode('utf-8-sig').strip()]))
    if header != POLEARM_CSV_HEADER:
        raise ValueError('The four-point CSV header does not match the original format.')
    replaced, result = False, [lines[0]]
    for line in lines[1:]:
        if not line.strip():
            result.append(line)
            continue
        row = next(csv.reader([line.decode('utf-8').strip()]))
        if int(row[0]) == frame:
            if not replaced:
                result.extend(new_rows)
                replaced = True
        else:
            result.append(line)
    if not replaced and new_rows:
        if result and not result[-1].endswith((b'\n', b'\r')):
            result[-1] += b'\r\n'
        result.extend(new_rows)
    return b''.join(result)


@dataclass
class LoadedFrame:
    entry: ImageEntry
    image: object
    instances: list
    visibility: list
    polearms: list
    hit: object
    snapshots: dict = field(default_factory=dict)
    csv_kind: str = 'none'
    polearm_data: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    from_video: bool = False


class AnnotationRepository:
    def __init__(self, selected, *, for_video=False):
        self.for_video = bool(for_video)
        self.root = (Path(selected).expanduser().resolve() if for_video
                     else resolve_data_folder(selected))
        if self.root.exists() and not self.root.is_dir():
            raise ValueError(f'The output location is not a folder: {self.root}')
        self.entries, self.ignored_images = scan_images(self.root, allow_empty=for_video)
        self.last_backup = None

    def paths(self, entry):
        name = entry.stem + '.txt'
        paths = {'image': entry.image_path,
                 'pose': self.root / 'labels' / name,
                 'red': self.root / 'labels_R' / name,
                 'blue': self.root / 'labels_B' / name,
                 'csv': self.root / 'gun_labels' / 'polearm4' / (entry.video + '.csv'),
                 'legacy': self.root / 'gun_labels' / 'polearm3' / (entry.video + '.csv'),
                 'hit': self.root / 'hit_area' / (entry.video + '.txt')}
        for k, sub in POLEARM_LEVELS.items():
            paths[f'k{k}'] = self.root / 'polearm_labels' / sub / name
        return paths

    def load(self, entry, frame_image=None):
        """Read an existing image, or attach a decoded video frame to the same labels.

        No directory, label, or image is created by loading. Existing labels are
        always reread, including when switching from the folder back to a video.
        """
        paths = self.paths(entry)
        snapshots = {path: _optional_bytes(path) for path in paths.values()}
        if frame_image is None:
            image = _decode_image(snapshots[paths['image']], paths['image'])
        else:
            if not isinstance(frame_image, np.ndarray) or frame_image.ndim != 3 or frame_image.shape[2] != 3:
                raise ValueError('The video decoder did not return a three-channel image.')
            image = frame_image.copy()
            if snapshots[paths['image']] is not None:
                saved_image = _decode_image(snapshots[paths['image']], paths['image'])
                if saved_image.shape[:2] != image.shape[:2]:
                    raise ValueError('The video frame and existing saved image have different dimensions.\n'
                                     'Do not reuse a video base name for resized or different footage.')
        height, width = image.shape[:2]
        if width < 1 or height < 1:
            raise ValueError('The current image has invalid dimensions.')
        instances, visibility = _pose_slots(self.root, entry, width, height)
        data, kind, warnings = {}, 'none', []
        if snapshots[paths['csv']] is not None:
            data = load_polearm_csv(str(paths['csv']))
            kind = 'four'
        elif snapshots[paths['legacy']] is not None:
            data = load_polearm_csv(str(paths['legacy']))
            kind = 'three'
            warnings.append('Legacy three-point CSV loaded. Complete or explicitly skip the rear grip before saving changed polearm data. The old CSV is kept.')
        if entry.frame in data:
            polearms = data[entry.frame]
        elif snapshots[paths['k4']] is not None:
            polearms = _read_k4(paths['k4'], width, height)
            warnings.append('polearm points loaded from k4_full. Missing CSV records are recovered from saved images when the polearm data is edited and saved.')
        elif any(snapshots[paths[f'k{k}']] for k in (1, 2, 3)):
            raise ValueError(f'{entry.stem}: only partial k1-k3 polearm labels are present.\n'
                             'Restore the matching four-point CSV or k4_full file before editing.')
        else:
            polearms = []
        hit_raw = snapshots[paths['hit']]
        hit = None if hit_raw is None else int(hit_raw.decode('utf-8-sig').strip())
        if hit is not None and hit not in (0, 1, 2, 3):
            raise ValueError(f'{paths["hit"]}: expected hit-region code 0, 1, 2, or 3.')
        self._assert_unchanged(snapshots)
        return LoadedFrame(entry, image, copy.deepcopy(instances), copy.deepcopy(visibility),
                           copy.deepcopy(polearms), hit, snapshots, kind, data, warnings,
                           from_video=frame_image is not None)

    @staticmethod
    def changed(loaded, instances, visibility, polearms, hit):
        return (instances != loaded.instances or visibility != loaded.visibility or
                polearms != loaded.polearms or hit != loaded.hit)

    @staticmethod
    def _assert_unchanged(snapshots):
        for path, expected in snapshots.items():
            if _optional_bytes(path) != expected:
                raise OSError(f'This source changed outside this tool: {path}\n'
                              'Your in-memory edits were not saved. Reopen the video/folder before applying edits again.')

    def _recover_missing_polearms(self, loaded):
        """A CSV shared by a video must not omit unedited k4-only frames when rebuilt."""
        result = copy.deepcopy(loaded.polearm_data)
        additions = {}
        entries = {entry.frame: entry for entry in self.entries if entry.video == loaded.entry.video}
        directory = self.root / 'polearm_labels' / 'k4_full'
        if not directory.is_dir():
            return result, additions
        for path in sorted(directory.iterdir()):
            if not path.is_file() or path.suffix.lower() != '.txt':
                continue
            match = _IMAGE_PATTERN.fullmatch(path.stem)
            if not match or match.group('video') != loaded.entry.video:
                continue
            frame = int(match.group('frame'))
            if frame in result or frame == loaded.entry.frame:
                continue
            raw = path.read_bytes()
            loaded.snapshots.setdefault(path, raw)
            if not raw.strip():
                result[frame] = []
                additions[frame] = []
                continue
            if frame not in entries:
                raise ValueError(f'Cannot reconstruct {path.name}: its saved image is missing.\n'
                                 'Restore the image or original CSV; no output was overwritten.')
            image_path = entries[frame].image_path
            image_raw = image_path.read_bytes()
            loaded.snapshots.setdefault(image_path, image_raw)
            image = _decode_image(image_raw, image_path)
            height, width = image.shape[:2]
            result[frame] = _read_k4(path, width, height)
            additions[frame] = result[frame]
        return result, additions

    def _commit(self, updates, snapshots):
        self._assert_unchanged(snapshots)
        changed = {Path(path): value for path, value in updates.items() if _optional_bytes(path) != value}
        if not changed:
            self.last_backup = None
            return
        for path in changed:
            if not path.resolve().is_relative_to(self.root.resolve()):
                raise ValueError(f'Refusing to write outside the selected data folder: {path}')
        # Persistent originals exist BEFORE any replacement, including deletion.
        backup_root = self.root / '_annotation_backups'
        backup_root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f_')
        backup_dir = Path(tempfile.mkdtemp(prefix=stamp, dir=str(backup_root)))
        backup_updates, log = {}, ['Pose and Polearm annotation backup', f'Created: {datetime.now().isoformat()}',
                                  'Existing images are never overwritten or removed. New video frames may be added.', '']
        for path, value in changed.items():
            relative = path.relative_to(self.root)
            old = _optional_bytes(path)
            if old is not None:
                backup_updates[backup_dir / relative] = old
                log.append(f'BACKED UP: {relative.as_posix()}  sha256={hashlib.sha256(old).hexdigest()}')
            else:
                log.append(f'NEW FILE (no previous file): {relative.as_posix()}')
            if value is None:
                log.append(f'REMOVED ON SAVE: {relative.as_posix()}')
        backup_updates[backup_dir / 'CHANGES.txt'] = ('\n'.join(log) + '\n').encode('utf-8')
        _write_files(backup_updates)
        self._assert_unchanged(snapshots)
        self.last_backup = backup_dir
        try:
            _write_files(changed)
        except Exception as exc:
            raise OSError(f'{exc}\nOriginal annotation backup: {backup_dir}') from exc

    def save(self, loaded, instances, visibility, polearms, hit):
        """Commit changed label groups, plus a new video frame only when needed.

        Folder images and already-existing video exports are never overwritten
        or deleted. Changed label files are backed up before replacement.
        """
        paths = self.paths(loaded.entry)
        height, width = loaded.image.shape[:2]
        updates = {}
        pose_changed = (instances != loaded.instances or visibility != loaded.visibility)
        polearm_changed = (polearms != loaded.polearms)
        hit_changed = (hit != loaded.hit)
        if hit is not None and hit not in (0, 1, 2, 3):
            raise ValueError('Hit region must be unselected or code 0, 1, 2, or 3.')
        has_annotations = any(instances) or bool(polearms)
        if (loaded.from_video and not has_annotations and not pose_changed
                and not polearm_changed and not hit_changed
                and loaded.snapshots[paths['image']] is None):
            raise ValueError('No annotations have been made on this frame. Use N to skip it;\n'
                             'empty labels are not automatically exported as negative samples.')
        if pose_changed:
            for key, raw in zip(('pose', 'red', 'blue'), _pose_bytes(instances, visibility, width, height)):
                updates[paths[key]] = raw
        if polearm_changed:
            _validate_polearms(polearms, width, height)
            recovered, additions = self._recover_missing_polearms(loaded)
            if loaded.csv_kind == 'four':
                raw = loaded.snapshots[paths['csv']]
                for frame, values in sorted(additions.items()):
                    if values:
                        raw = _replace_csv_frame(raw, frame, values)
                    elif frame not in loaded.polearm_data:
                        row = _polearm_csv_bytes({frame: []}).splitlines(keepends=True)[1]
                        raw = raw + (b'' if raw.endswith((b'\n', b'\r')) else b'\r\n') + row
                updates[paths['csv']] = _replace_csv_frame(raw, loaded.entry.frame, polearms)
            else:
                if polearms:
                    recovered[loaded.entry.frame] = copy.deepcopy(polearms)
                else:
                    recovered.pop(loaded.entry.frame, None)
                updates[paths['csv']] = _polearm_csv_bytes(recovered)
            for k in range(1, 5):
                lines = [line for line in (polearm_yolo_line(s, k, width, height) for s in polearms) if line]
                updates[paths[f'k{k}']] = (''.join(line + '\n' for line in lines).encode('utf-8')
                                          if polearms else None)
        if hit_changed:
            updates[paths['hit']] = None if hit is None else str(hit).encode('utf-8')
        if loaded.from_video and has_annotations and loaded.snapshots[paths['image']] is None:
            # Validate everything before publishing a previously unsaved frame.
            _pose_bytes(instances, visibility, width, height)
            _validate_polearms(polearms, width, height)
            ok, encoded = cv2.imencode('.jpg', loaded.image)
            if not ok or encoded is None or encoded.size == 0:
                raise OSError('Frame image encoding failed. No output was committed.')
            updates[paths['image']] = encoded.tobytes()
        self._commit(updates, loaded.snapshots)
        # Update memory only after a successful write. Existing JPG bytes stay intact.
        loaded.instances = copy.deepcopy(instances)
        loaded.visibility = copy.deepcopy(visibility)
        loaded.polearms = copy.deepcopy(polearms)
        loaded.hit = hit
        for path, value in updates.items():
            loaded.snapshots[path] = value
        if polearm_changed:
            loaded.csv_kind = 'four'
            loaded.polearm_data = load_polearm_csv(str(paths['csv']))
        if paths['image'] in updates and loaded.entry not in self.entries:
            self.entries.append(loaded.entry)
            self.entries.sort(key=lambda item: (item.video.casefold(), item.video, item.frame))
        return self.last_backup



class VideoSource:
    """OpenCV indexed-video adapter; this class has no Qt dependency."""
    def __init__(self, path):
        self.path = Path(path).expanduser().resolve()
        if not self.path.is_file():
            raise ValueError(f'Video not found: {self.path}')
        self.video = self.path.stem
        self.cap = cv2.VideoCapture(str(self.path))
        try:
            if not self.cap.isOpened():
                raise OSError('Cannot open this video. Check its codec and file permissions.')
            count = self.cap.get(cv2.CAP_PROP_FRAME_COUNT)
            if not math.isfinite(count) or count < 1:
                raise OSError('The decoder cannot report a valid frame count for this video.')
            self.total_frames = int(count)
            fps = self.cap.get(cv2.CAP_PROP_FPS)
            self.fps = float(fps) if math.isfinite(fps) and fps > 0 else None
        except Exception:
            self.close()
            raise

    def read(self, index):
        if not isinstance(index, int) or not (0 <= index < self.total_frames):
            raise ValueError(f'Frame index must be between 0 and {self.total_frames-1}.')
        if self.cap is None:
            raise OSError('The video is closed.')
        position = self.cap.get(cv2.CAP_PROP_POS_FRAMES)
        if not math.isfinite(position) or abs(position-index) > 0.25:
            if not self.cap.set(cv2.CAP_PROP_POS_FRAMES, index):
                raise OSError(f'The decoder could not seek to frame {index}.')
        ok, frame = self.cap.read()
        if not ok or frame is None or frame.size == 0:
            raise OSError(f'Cannot decode frame {index}. The current display is retained.')
        position_after = self.cap.get(cv2.CAP_PROP_POS_FRAMES)
        if (math.isfinite(position_after) and position_after > 0
                and abs(position_after-(index+1)) > 0.5):
            raise OSError(f'The decoder returned a different frame position ({position_after}).\n'
                          'No annotation was attached to the requested frame.')
        return frame

    def entry(self, root, index):
        return ImageEntry(Path(root) / 'images' / f'{self.video}_f{index:06d}.jpg',
                          self.video, index)

    def close(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()


class PoseLabelWidget(QtWidgets.QLabel):
    """Shared drawing and sequential annotation implementation."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        # A plain QLabel does not take keyboard focus on a click. Without this,
        # the hit-region combo can keep consuming 1/2 after body annotation.
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.mode = 1   # 1 = pose (17 points), 2 = polearm (4 points per object; multiple objects).
        # {frame_idx: [[tip, head_end, grip, grip2], ...]}; each point is (x, y, v) or None.
        # An unfinished polearm has fewer than 4 entries; missing entries are not automatically marked skipped.
        self.polearms = {}
        self.bbox_preview = 0    # polearm bounding-box preview: 0 = off; 1-4 = k1-k4.
        
        # ===== Annotation data =====
        # instances = [[(x, y), ... 17 points], [(x, y), ...], ...]
        self.instances = [[]]    # Start with at least one empty person slot.
        self.pose_visibility = [[]]
        self._saved_state = None
        self._label_load_error = None
        self.current_pid = 0     # Person currently being annotated (person ID).

        self.current_img = None  # Current frame as an OpenCV BGR image.
        self.img_path = None     # Output .jpg path for this frame, inside IMAGE_DIR.

        # ===== View state (zoom and pan) =====
        self.zoom = 1.0
        self.base_zoom = 1.0
        self.offset = QtCore.QPoint(0, 0)  # Top-left position of the scaled image within the widget.
        self.dragging = False
        self.last_pos = QtCore.QPoint(0, 0)
        self.display_img = None

        # Mouse position for the hint displayed near the cursor.
        self.cursor_pos = None

        # Native Qt text stays sharp at the monitor's actual device pixel ratio.
        self._ui_scale = 1.0
        self._overlay_font = QtGui.QFont(QtWidgets.QApplication.font())
        self._overlay_font.setPointSizeF(11.0)


    def set_ui_scale(self, scale, ui_font):
        """Update display-only text without changing any annotation coordinates."""
        self._ui_scale = float(scale)
        self._overlay_font = QtGui.QFont(ui_font)
        self._overlay_font.setPointSizeF(11.0 * self._ui_scale)
        self.update()


    @property
    def points(self):
        """Convenient access to the points of the currently selected person (current_pid)."""
        return self.instances[self.current_pid]


    def frame_state(self):
        """Keep an in-memory snapshot of this frame without introducing a new data format."""
        return copy.deepcopy((self.instances, self.pose_visibility,
                              self.frame_idx in self.polearms,
                              self.polearms.get(self.frame_idx, [])))


    def remember_saved(self):
        self._saved_state = self.frame_state()


    def has_unsaved_changes(self):
        return (self.current_img is not None and self._saved_state is not None
                and self.frame_state() != self._saved_state)


    def discard_changes(self):
        if self._saved_state is None:
            return
        self.instances, self.pose_visibility, present, polearms = copy.deepcopy(self._saved_state)
        if present:
            self.polearms[self.frame_idx] = polearms
        else:
            self.polearms.pop(self.frame_idx, None)
        self.current_pid = min(self.current_pid, len(self.instances)-1)
        self.update_display()


    def init_view(self):
        """Calculate a fit-to-widget scale and centered position from the widget and image sizes."""
        if self.current_img is None:
            return
        h, w = self.current_img.shape[:2]
        if self.width() <= 0 or self.height() <= 0:
            return

        # Fit the entire image in the widget using the smaller scale factor.
        self.base_zoom = min(self.width() / w, self.height() / h)
        self.zoom = self.base_zoom

        zw, zh = int(w * self.zoom), int(h * self.zoom)
        self.offset = QtCore.QPoint(
            (self.width() - zw) // 2,
            (self.height() - zh) // 2
        )


    def reset_view(self):
        """Reset to the initial scale and centered position (M key)."""
        if self.current_img is None:
            return
        self.init_view()
        self.update_display()
        print('🔄 View reset to its initial scale and centered position')


    def resizeEvent(self, event):
        """Refit the image when the right-side widget changes size."""
        super().resizeEvent(event)
        if self.current_img is not None:
            self.init_view()
            self.update_display()


    def paintEvent(self, event):
        if self.display_img is None:
            super().paintEvent(event)
            return
        painter = QtGui.QPainter(self)
        painter.drawImage(0, 0, self.display_img)
        self._paint_text_overlay(painter)


    def _paint_text_overlay(self, painter):
        """Draw readable status/cursor text in logical widget coordinates."""
        painter.setRenderHint(QtGui.QPainter.TextAntialiasing, True)
        painter.setFont(self._overlay_font)
        metrics = QtGui.QFontMetrics(self._overlay_font)
        margin = max(6, round(10 * self._ui_scale))
        usable_width = max(1, self.width() - 2 * margin)
        flags = int(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop | QtCore.Qt.TextWordWrap)
        mode_name = 'POSE (17 points)' if self.mode == 1 else 'POLEARM (4 points)'
        if self.bbox_preview:
            mode_name += f" | BBox: {POLEARM_LEVELS[self.bbox_preview]}"
        person_info = ' | '.join(
            f"P{pid}:{len(pts)}/{len(KEYPOINT_NAMES)}"
            for pid, pts in enumerate(self.instances)
        ) if self.instances else 'no person'
        interaction = getattr(self, 'interaction_mode', 'add').upper()
        text = (f"Mode: {mode_name} | Action: {interaction} | Zoom: {self.zoom:.2f}x | "
                f"Persons: {len(self.instances)} | {person_info}")
        painter.setPen(QtGui.QColor(255, 255, 0))
        painter.drawText(QtCore.QRect(margin, margin, usable_width,
                         max(1, self.height() - 2 * margin)), flags, text)

        next_text = self._input_hint() if hasattr(self, '_input_hint') else None
        if self.cursor_pos is None or not next_text:
            return
        # Measure the real hint, not a fixed 260-pixel rectangle.
        hint_width = min(usable_width, metrics.horizontalAdvance(next_text) + 2)
        rect = metrics.boundingRect(QtCore.QRect(0, 0, hint_width, 10000),
                                    flags, next_text)
        hint_height = min(rect.height() + 2, max(1, self.height() - 2 * margin))
        x = max(margin, min(self.cursor_pos.x() + margin,
                           self.width() - hint_width - margin))
        y = max(margin, min(self.cursor_pos.y() + margin,
                           self.height() - hint_height - margin))
        painter.setPen(QtGui.QColor(0, 255, 0))
        painter.drawText(QtCore.QRect(x, y, hint_width, hint_height), flags, next_text)


    def update_display(self):
        """Core rendering sequence:
           1. Scale current_img.
           2. Draw skeletons and points for all people, highlighting the selected person.
           3. Place the image on a widget-sized canvas with the pan offset.
           4. Native Qt paints DPI-aware text on top in paintEvent.
        """
      
        if self.current_img is None:
            return
        if self.width() <= 0 or self.height() <= 0:
            return

        img = self.current_img.copy()
        h, w = img.shape[:2]
        zoom_w, zoom_h = int(w * self.zoom), int(h * self.zoom)
        if zoom_w <= 0 or zoom_h <= 0:
            return

        # Step 1: Resize the image.
        img = cv2.resize(img, (zoom_w, zoom_h), interpolation=cv2.INTER_LINEAR)

        # Step 2: Draw skeletons and keypoints for all people.
        for pid, pts in enumerate(self.instances):
            is_current = (pid == self.current_pid)
            visibility = self.pose_visibility[pid] if pid < len(self.pose_visibility) else []
            visible = lambda i: visibility[i] if i < len(visibility) else V_VISIBLE

            # Draw skeleton edges first.
            for a, b in SKELETON_EDGES:
                if a < len(pts) and b < len(pts) and visible(a) and visible(b):
                    x1, y1 = pts[a]
                    x2, y2 = pts[b]
                    zx1, zy1 = int(x1 * self.zoom), int(y1 * self.zoom)
                    zx2, zy2 = int(x2 * self.zoom), int(y2 * self.zoom)

                    # Use different colors for the left side, right side, head, and torso.
                    if (a in [5, 7, 9, 11, 13, 15] or b in [5, 7, 9, 11, 13, 15]):
                        # Left side.
                        color = (255, 0, 255) if is_current else (128, 0, 128)
                    elif (a in [6, 8, 10, 12, 14, 16] or b in [6, 8, 10, 12, 14, 16]):
                        # Right side.
                        color = (0, 255, 255) if is_current else (0, 128, 128)
                    elif (a in [0, 1, 2, 3, 4] and b in [0, 1, 2, 3, 4]):
                        # Head.
                        color = (255, 255, 255) if is_current else (160, 160, 160)
                    else:
                        # Torso.
                        color = (255, 255, 0) if is_current else (128, 128, 0)

                    cv2.line(img, (zx1, zy1), (zx2, zy2), color, 2)

            # Draw keypoints next.
            for i, (x, y) in enumerate(pts):
                if visible(i) == V_HIDDEN:
                    continue
                zx, zy = int(x * self.zoom), int(y * self.zoom)
                c = (0, 255, 0) if is_current else (0, 128, 0)
                cv2.circle(img, (zx, zy), 4, c, 1 if visible(i) == V_ESTIMATED else -1)
                # Display pid:i to identify the person and keypoint index.
                cv2.putText(img, f"{pid}:{i}", (zx + 5, zy - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1)

        # Step 3: Place the image on the canvas, applying the pan offset.
        canvas = np.zeros((self.height(), self.width(), 3), dtype=np.uint8)
        ox, oy = self.offset.x(), self.offset.y()

        sx1 = max(0, -ox)
        sy1 = max(0, -oy)
        sx2 = min(zoom_w, self.width() - ox)
        sy2 = min(zoom_h, self.height() - oy)
        dx1 = max(0, ox)
        dy1 = max(0, oy)

        if sx2 > sx1 and sy2 > sy1:
            crop = img[sy1:sy2, sx1:sx2]
            ch, cw = crop.shape[:2]
            canvas[dy1:dy1 + ch, dx1:dx1 + cw] = crop

        # ---- Step 3.5: Draw polearms on the canvas (4 points each; multiple polearms per frame). ----
        self.draw_polearms(canvas)

        # QImage owns its pixels; UI text is painted separately and never exported.
        h_c, w_c = canvas.shape[:2]
        self.display_img = QtGui.QImage(
            canvas.data, w_c, h_c, 3 * w_c, QtGui.QImage.Format_BGR888
        ).copy()
        self.update()


    POLEARM_COLORS = [(0, 0, 255), (0, 165, 255), (255, 128, 0), (255, 0, 200)]

    def to_canvas(self, p):
        return int(p[0] * self.zoom + self.offset.x()), int(p[1] * self.zoom + self.offset.y())


    def draw_polearms(self, canvas):
        h, w = self.current_img.shape[:2]
        for sid, polearm in enumerate(self.polearms.get(self.frame_idx, [])):
            # Bounding-box preview uses the color of the last keypoint in the selected annotation level.
            if self.bbox_preview:
                box = polearm_bbox(polearm, self.bbox_preview, w, h)
                if box is not None:
                    cv2.rectangle(canvas, self.to_canvas(box[:2]), self.to_canvas(box[2:]),
                                  self.POLEARM_COLORS[self.bbox_preview - 1], 1)
            # Connect consecutive LOCATED points in the original annotation order.
            # A skipped front grip stays absent: tip -> head_end -> grip2.
            # This only changes drawing; coordinates, indices and v flags are preserved.
            located = [(i, p) for i, p in enumerate(polearm)
                       if p is not None and kpt_v(p) in (V_ESTIMATED, V_VISIBLE)]
            for (a, pa), (b, pb) in zip(located, located[1:]):
                thickness = 2 if (a, b) == (0, 1) else 1
                cv2.line(canvas, self.to_canvas(pa), self.to_canvas(pb),
                         (0, 255, 255), thickness, cv2.LINE_AA)
            for i, p in located:
                c = self.to_canvas(p)
                estimated = kpt_v(p) == V_ESTIMATED
                # Visible = filled circle; estimated (v=1) = hollow circle with "?" in the label.
                cv2.circle(canvas, c, 5, self.POLEARM_COLORS[i], 2 if estimated else -1)
                cv2.putText(canvas, f"S{sid}:{i}{'?' if estimated else ''}", (c[0] + 7, c[1] - 7),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, self.POLEARM_COLORS[i], 1, cv2.LINE_AA)


    def next_polearm_slot(self):
        """Return the next (polearm index, keypoint index) to annotate in this frame."""
        polearms = self.polearms.get(self.frame_idx, [])
        # Find the first unfinished polearm; imported legacy 3-point records lack the rear grip.
        for sid, polearm in enumerate(polearms):
            if len(polearm) < NUM_POLEARM_KPT:
                return sid, len(polearm)
        return len(polearms), 0


    def add_polearm_point(self, p):
        """Add a polearm point: p=(x, y, v), or None for an explicit v=0 skip; start a new polearm after four entries."""
        sid, slot = self.next_polearm_slot()
        polearms = self.polearms.setdefault(self.frame_idx, [])
        if sid == len(polearms):
            polearms.append([])
        polearms[sid].append(p)
        if p is None:
            state = 'Skipped (v=0)'
        else:
            state = f"({p[0]}, {p[1]}) " + ('Estimated (v=1)' if kpt_v(p) == V_ESTIMATED else 'Visible (v=2)')
        print(f"[polearm] Frame {self.frame_idx} S{sid} {POLEARM_KPT_NAMES_ZH[slot]}: {state}")
        self.update_display()


    def cycle_bbox_preview(self):
        self.bbox_preview = (self.bbox_preview + 1) % (len(POLEARM_LEVELS) + 1)
        print(f"🔁 Bbox preview: {POLEARM_LEVELS.get(self.bbox_preview, 'Off')}")
        self.update_display()


    def mousePressEvent(self, e):
        if e.button() in (QtCore.Qt.LeftButton, QtCore.Qt.RightButton):
            self.setFocus(QtCore.Qt.MouseFocusReason)
        if self.current_img is None:
            return
        if e.button() == QtCore.Qt.LeftButton:
            x = (e.x() - self.offset.x()) / self.zoom
            y = (e.y() - self.offset.y()) / self.zoom
            h, w = self.current_img.shape[:2]
            if not (0 <= x < w and 0 <= y < h):
                return
            x, y = int(x), int(y)
            if self.mode == 1:
                if len(self.points) >= len(KEYPOINT_NAMES):
                    self.instances.append([])
                    self.pose_visibility.append([])
                    self.current_pid = len(self.instances)-1
                    print(f'➕ Added person {self.current_pid}')
                self.points.append((x, y))
                self.pose_visibility[self.current_pid].append(V_VISIBLE)
                self.update_display()
            elif self.mode == 2:
                shift = bool(e.modifiers() & QtCore.Qt.ShiftModifier)
                self.add_polearm_point((x, y, V_ESTIMATED if shift else V_VISIBLE))
        elif e.button() == QtCore.Qt.RightButton:
            self.dragging = True
            self.last_pos = e.pos()


    def mouseMoveEvent(self, e):
        self.cursor_pos = e.pos()
        if self.dragging:
            delta = e.pos() - self.last_pos
            self.offset += delta
            self.last_pos = e.pos()
        self.update_display()


    def mouseReleaseEvent(self, e):
        if e.button() == QtCore.Qt.RightButton:
            self.dragging = False


    def wheelEvent(self, e):
        """Zoom in or out with the mouse wheel, centered on the cursor."""
        if self.current_img is None:
            return
        angle = e.angleDelta().y()
        factor = 1.25 if angle > 0 else 1 / 1.25
        old_zoom = self.zoom

        # Do not zoom out below base_zoom.
        self.zoom = max(self.base_zoom, min(max(4.0, self.base_zoom), self.zoom * factor))
        if abs(self.zoom - old_zoom) < 1e-3:
            return

        cursor = e.pos()
        x = (cursor.x() - self.offset.x()) / old_zoom
        y = (cursor.y() - self.offset.y()) / old_zoom
        new_offset = cursor - QtCore.QPoint(int(x * self.zoom), int(y * self.zoom))
        self.offset = new_offset
        self.update_display()


    def delete_last_point(self):
        """D deletes a point in the current mode; empty person slots do not shift the other P0/P1 identity."""
        if self.current_img is None:
            return
        if self.mode == 1:
            if self.points:
                self.points.pop()
                self.pose_visibility[self.current_pid].pop()
            elif self.current_pid > 0:
                self.current_pid -= 1
        elif self.mode == 2:
            polearms = self.polearms.get(self.frame_idx, [])
            if polearms:
                # Keep the D-key behavior: remove trailing X-skipped entries, then delete the last actual point.
                while len(polearms[-1]) > 1 and polearms[-1][-1] is None:
                    polearms[-1].pop()
                if polearms[-1]:
                    polearms[-1].pop()
                if not polearms[-1]:
                    polearms.pop()
        self.update_display()


    def clear_points(self):
        """R clears all body points in the current frame, as in the original interface."""
        self.instances = [[]]
        self.pose_visibility = [[]]
        self.current_pid = 0
        self.update_display()


    def switch_person(self, delta):
        """
        B / F: select the previous / next person for editing.
        delta = -1 or +1.
        """
        if not self.instances:
            self.instances = [[]]
            self.pose_visibility = [[]]
            self.current_pid = 0
        else:
            self.current_pid = (self.current_pid + delta) % len(self.instances)
        print(f"🔁 Editing P{self.current_pid}")
        self.update_display()




class AnnotationWidget(PoseLabelWidget):
    """Shared canvas with separate source, annotation-type and interaction modes."""
    annotationChanged = QtCore.pyqtSignal()
    interactionChanged = QtCore.pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.repository = None
        self.source_kind = None
        self.loaded = None
        self.hit_value = None
        self.selected = None  # (annotation mode, object index, keypoint index)
        self._drag_point = None
        self._pending_refill = None
        # Source (video/folder) and interaction (add/edit) are separate choices.
        # Keep body and polearm choices separate when switching with 1 / 2.
        self._interaction_modes = {1: 'edit', 2: 'edit'}
        self._return_to_edit = {1: False, 2: False}

    @property
    def interaction_mode(self):
        return self._interaction_modes[self.mode]

    def set_interaction_mode(self, action, *, auto_return=False):
        """Choose sequential addition or hit-tested editing without altering labels."""
        if action not in ('add', 'edit'):
            raise ValueError('Interaction mode must be add or edit.')
        self._interaction_modes[self.mode] = action
        self._return_to_edit[self.mode] = action == 'add' and bool(auto_return)
        self.selected = self._drag_point = self._pending_refill = None
        self.update_display()
        self.interactionChanged.emit(action)

    def set_annotation_mode(self, mode):
        """1 / 2 changes only the annotation type, not the frame or its data."""
        if mode not in (1, 2):
            raise ValueError('Annotation mode must be 1 (body) or 2 (polearm).')
        self.mode = mode
        self.selected = self._drag_point = self._pending_refill = None
        self.update_display()
        self.interactionChanged.emit(self.interaction_mode)

    def _next_body_point(self):
        """Resume an unfinished person before allocating another person ID."""
        if (0 <= self.current_pid < len(self.instances)
                and len(self.instances[self.current_pid]) < len(KEYPOINT_NAMES)):
            return self.current_pid, len(self.instances[self.current_pid])
        for pid, points in enumerate(self.instances):
            if len(points) < len(KEYPOINT_NAMES):
                return pid, len(points)
        return len(self.instances), 0

    def _has_incomplete_object(self):
        if self.mode == 1:
            return not self.instances or any(len(p) < len(KEYPOINT_NAMES) for p in self.instances)
        polearms = self.polearms.get(self.frame_idx, [])
        return not polearms or any(len(p) < NUM_POLEARM_KPT for p in polearms)

    def _append_point(self, xy, estimated=False):
        """Append in the fixed COCO17 / four-point order; never hit-test here."""
        self.selected = self._drag_point = self._pending_refill = None
        if self.mode == 1:
            if xy is None:
                return False
            pid, index = self._next_body_point()
            if pid == len(self.instances):
                self.instances.append([])
                self.pose_visibility.append([])
            self.current_pid = pid
            self.instances[pid].append(xy)
            self.pose_visibility[pid].append(V_VISIBLE)
            complete = len(self.instances[pid]) == len(KEYPOINT_NAMES)
        else:
            sid, index = self.next_polearm_slot()
            self.add_polearm_point(None if xy is None else
                                   (*xy, V_ESTIMATED if estimated else V_VISIBLE))
            complete = len(self.polearms[self.frame_idx][sid]) == NUM_POLEARM_KPT
        self.annotationChanged.emit()
        # D and Ctrl+click temporarily enter addition for one repair/object.
        # Explicit A / Add points keeps addition active for subsequent objects.
        if complete and self._return_to_edit[self.mode]:
            self.set_interaction_mode('edit')
        else:
            self.update_display()
        return True

    def _selection_exists(self, selection):
        if selection is None:
            return False
        mode, object_id, index = selection
        if object_id < 0 or index < 0:
            return False
        if mode == 1:
            return (object_id < len(self.instances)
                    and index < len(self.instances[object_id]))
        polearms = self.polearms.get(self.frame_idx, [])
        return mode == 2 and object_id < len(polearms) and index < len(polearms[object_id])

    def _input_hint(self):
        if (self._pending_refill is not None and self._pending_refill[0] == self.mode
                and self._selection_exists(self._pending_refill)):
            _, sid, index = self._pending_refill
            return (f'S{sid} Replace: {POLEARM_KPT_NAMES_ZH[index]} '
                    '(click to locate; E to keep skipped)')
        if self.interaction_mode == 'edit':
            if self._has_incomplete_object():
                return 'EDIT: drag a point | A: complete points | Ctrl+click: add'
            return 'EDIT: drag a point | A or Ctrl+click: add another object'
        if self.mode == 1:
            pid, index = self._next_body_point()
            return f'P{pid} Next: {index:02d} {KEYPOINT_NAMES_ZH[index]}'
        sid, index = self.next_polearm_slot()
        return (f'S{sid} Next: {index} {POLEARM_KPT_NAMES_ZH[index]} '
                '(Shift=estimate X=skip)')

    def load_saved_frame(self, repository, loaded):
        previous_source = self.source_kind
        self.repository, self.loaded = repository, loaded
        self.source_kind = 'video' if loaded.from_video else 'folder'
        if previous_source != self.source_kind:
            action = 'add' if self.source_kind == 'video' else 'edit'
            self._interaction_modes = {1: action, 2: action}
        else:
            for mode in (1, 2):
                if self._return_to_edit[mode]:
                    self._interaction_modes[mode] = 'edit'
        self._return_to_edit = {1: False, 2: False}
        self.frame_idx = loaded.entry.frame
        self.video_basename = loaded.entry.video
        self.img_path = str(loaded.entry.image_path)
        self.current_img = loaded.image.copy()
        self.instances = copy.deepcopy(loaded.instances) or [[]]
        self.pose_visibility = copy.deepcopy(loaded.visibility) or [[]]
        self.polearms = {self.frame_idx: copy.deepcopy(loaded.polearms)}
        self.current_pid = next((pid for pid, points in enumerate(self.instances) if points), 0)
        self.hit_value = loaded.hit
        self.selected = self._drag_point = self._pending_refill = None
        self.dragging = False
        self.cursor_pos = None
        self._label_load_error = None
        self.remember_saved()
        self.init_view()
        self.update_display()
        self.annotationChanged.emit()
        self.interactionChanged.emit(self.interaction_mode)

    def has_unsaved_changes(self):
        return bool(self.loaded and self.repository.changed(
            self.loaded, self.instances, self.pose_visibility,
            self.polearms.get(self.frame_idx, []), self.hit_value))

    def discard_changes(self):
        if self.loaded is None:
            return
        self.instances = copy.deepcopy(self.loaded.instances) or [[]]
        self.pose_visibility = copy.deepcopy(self.loaded.visibility) or [[]]
        self.polearms = {self.frame_idx: copy.deepcopy(self.loaded.polearms)}
        self.hit_value = self.loaded.hit
        self.current_pid = max(0, min(self.current_pid, len(self.instances)-1))
        self.selected = self._drag_point = self._pending_refill = None
        for mode in (1, 2):
            if self._return_to_edit[mode]:
                self._interaction_modes[mode] = 'edit'
        self._return_to_edit = {1: False, 2: False}
        self.remember_saved()
        self.update_display()
        self.annotationChanged.emit()
        self.interactionChanged.emit(self.interaction_mode)

    def save_label(self):
        if self.loaded is None:
            return False
        try:
            backup = self.repository.save(self.loaded, self.instances, self.pose_visibility,
                                          self.polearms.get(self.frame_idx, []), self.hit_value)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, 'Not Saved',
                f'{exc}\n\nYour changes remain in the editor. The tool will not advance.')
            return False
        self.remember_saved()
        self.annotationChanged.emit()
        print(f'Saved annotations: {self.loaded.entry.stem}' +
              (f'\nOriginal files backed up to: {backup}' if backup else ' (no file changes)'))
        return True

    def _point_value(self, selection):
        if not self._selection_exists(selection):
            return None
        mode, object_id, index = selection
        if mode == 1:
            if object_id >= len(self.instances) or index >= len(self.instances[object_id]):
                return None
            return (*self.instances[object_id][index], self.pose_visibility[object_id][index])
        polearms = self.polearms.get(self.frame_idx, [])
        if object_id >= len(polearms) or index >= len(polearms[object_id]):
            return None
        return polearms[object_id][index]

    def _set_point(self, selection, x, y, visibility=None):
        if not self._selection_exists(selection):
            raise ValueError('The selected point no longer exists. Select it again.')
        mode, object_id, index = selection
        previous = self._point_value(selection)
        state = (kpt_v(previous) if previous is not None else V_VISIBLE) if visibility is None else visibility
        if mode == 1:
            self.instances[object_id][index] = (x, y)
            self.pose_visibility[object_id][index] = state
            self.current_pid = object_id
        else:
            self.polearms[self.frame_idx][object_id][index] = (x, y, state)
        self.annotationChanged.emit()
        self.update_display()

    def _nearest_point(self, pos):
        if self.current_img is None:
            return None
        radius = max(8, min(18, round(10 * self._ui_scale)))
        best_distance, best = float(radius * radius), None
        if self.mode == 1:
            # Prefer the active person when two annotations occupy the same pixel.
            order = sorted(range(len(self.instances)), key=lambda pid: pid != self.current_pid)
            candidates = ((1, pid, k, point) for pid in order
                          for k, point in enumerate(self.instances[pid])
                          if self.pose_visibility[pid][k] > 0)
        else:
            candidates = ((2, sid, k, point) for sid, polearm in enumerate(self.polearms.get(self.frame_idx, []))
                          for k, point in enumerate(polearm) if point is not None)
        for mode, obj, k, point in candidates:
            x, y = self.to_canvas(point)
            distance = (pos.x()-x)**2 + (pos.y()-y)**2
            if distance < best_distance:
                best_distance, best = distance, (mode, obj, k)
        return best

    def _image_position(self, pos, clamp=False):
        if self.current_img is None or self.zoom <= 0:
            return None
        height, width = self.current_img.shape[:2]
        x = (pos.x()-self.offset.x()) / self.zoom
        y = (pos.y()-self.offset.y()) / self.zoom
        if not clamp and not (0 <= x < width and 0 <= y < height):
            return None
        return (max(0, min(width-1, int(round(x)))),
                max(0, min(height-1, int(round(y)))))

    def mousePressEvent(self, e):
        if e.button() in (QtCore.Qt.LeftButton, QtCore.Qt.RightButton):
            self.setFocus(QtCore.Qt.MouseFocusReason)
        if self.current_img is None:
            return
        if e.button() == QtCore.Qt.RightButton:
            self.dragging = True
            self.last_pos = e.pos()
            return
        if e.button() != QtCore.Qt.LeftButton:
            return
        xy = self._image_position(e.pos())
        if xy is None:
            return
        self.cursor_pos = e.pos()
        force_add = bool(e.modifiers() & QtCore.Qt.ControlModifier)
        estimate = bool(e.modifiers() & QtCore.Qt.ShiftModifier)

        # Addition has priority over selection. In particular, a replacement
        # head/grip/body point may occupy the same pixel as an existing point.
        if force_add or self.interaction_mode == 'add':
            if force_add and self.interaction_mode != 'add':
                self.set_interaction_mode('add', auto_return=True)
            self._append_point(xy, estimate)
            return

        # Explicitly refill the point just skipped with X before any hit-test.
        target = self._pending_refill
        if (target is not None and target[0] == self.mode
                and self._selection_exists(target) and self._point_value(target) is None):
            self._pending_refill = None
            self.selected = self._drag_point = target
            self._set_point(target, *xy, V_ESTIMATED if estimate else V_VISIBLE)
            return
        self._pending_refill = None

        nearest = self._nearest_point(e.pos())
        if nearest is not None:
            self.selected = self._drag_point = nearest
            if nearest[0] == 1:
                self.current_pid = nearest[1]
            if estimate and nearest[0] == 2:
                old = self._point_value(nearest)
                self._set_point(nearest, old[0], old[1], V_ESTIMATED)
            self.update_display()
            return
        self.selected = self._drag_point = None
        # A blank click starts/resumes an unfinished object. Subsequent clicks
        # stay in addition until it is complete, including closely spaced points.
        if self._has_incomplete_object():
            self.set_interaction_mode('add', auto_return=True)
            self._append_point(xy, estimate)
        else:
            self.update_display()  # Complete objects: A or Ctrl+click to add.

    def mouseMoveEvent(self, e):
        self.cursor_pos = e.pos()
        if self._drag_point is not None:
            xy = self._image_position(e.pos(), clamp=True)
            if xy is not None:
                self._set_point(self._drag_point, *xy)
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if e.button() == QtCore.Qt.LeftButton:
            self._drag_point = None
        super().mouseReleaseEvent(e)

    def _paint_text_overlay(self, painter):
        super()._paint_text_overlay(painter)
        if self.selected is None:
            return
        point = self._point_value(self.selected)
        if point is not None and kpt_v(point) > 0:
            x, y = self.to_canvas(point)
            painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255), 2))
            painter.setBrush(QtCore.Qt.NoBrush)
            radius = max(8, round(8 * self._ui_scale))
            painter.drawEllipse(QtCore.QPoint(x, y), radius, radius)

    def toggle_selected_visibility(self):
        if self.interaction_mode != 'edit':
            return
        if not self.selected or self.selected[0] != self.mode:
            return
        point = self._point_value(self.selected)
        if point is None or kpt_v(point) == 0:
            return
        flag = V_VISIBLE if kpt_v(point) == V_ESTIMATED else V_ESTIMATED
        self._set_point(self.selected, point[0], point[1], flag)

    def skip_polearm_point(self):
        if self.current_img is None or self.mode != 2:
            return
        if self.interaction_mode == 'add':
            self._append_point(None)
            return
        if self.selected and self.selected[0] == 2 and self._selection_exists(self.selected):
            _, sid, index = self.selected
            self.polearms[self.frame_idx][sid][index] = None
            self._drag_point = None
            self._pending_refill = self.selected
            self.annotationChanged.emit()
            self.update_display()
        elif self._has_incomplete_object():
            self.set_interaction_mode('add', auto_return=True)
            self._append_point(None)

    def delete_last_point(self):
        if self.current_img is None:
            return
        before = self.frame_state()
        return_to_edit = (self.interaction_mode == 'edit' or self._return_to_edit[self.mode])
        self.selected = self._drag_point = self._pending_refill = None
        super().delete_last_point()
        if self.frame_state() != before:
            # Also works when D removed an entire last polearm and another
            # completed polearm remains. The next click starts its replacement.
            self.set_interaction_mode('add', auto_return=return_to_edit)
        self.annotationChanged.emit()

    def clear_points(self):
        self.selected = self._drag_point = self._pending_refill = None
        super().clear_points()
        if self.current_img is not None:
            return_to_edit = (self._interaction_modes[1] == 'edit' or self._return_to_edit[1])
            self._interaction_modes[1] = 'add'
            self._return_to_edit[1] = return_to_edit
            self.interactionChanged.emit(self.interaction_mode)
        self.annotationChanged.emit()

    def switch_person(self, delta):
        self.selected = self._drag_point = self._pending_refill = None
        super().switch_person(delta)


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PolearmMark: Pose and Polearm Annotation Tool")
        self.setMinimumSize(640, 400)
        screen = QtWidgets.QApplication.primaryScreen()
        available = screen.availableGeometry() if screen else QtCore.QRect(0, 0, 1280, 800)
        self.resize(min(1280, max(640, available.width() - 40)),
                    min(720, max(400, available.height() - 60)))
        self._base_ui_font = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.GeneralFont)
        # Use a screen-readable sans-serif face rather than a document/serif fallback.
        families = set(QtGui.QFontDatabase().families())
        for family in ('Segoe UI', 'Noto Sans', 'DejaVu Sans', 'Arial'):
            if family in families:
                self._base_ui_font.setFamily(family)
                break
        self._base_ui_font.setStyleHint(QtGui.QFont.SansSerif)
        self._responsive_labels = []
        self._screen_signal_connected = False
        self._ui_resize_timer = QtCore.QTimer(self)
        self._ui_resize_timer.setSingleShot(True)
        self._ui_resize_timer.setInterval(35)
        self._ui_resize_timer.timeout.connect(self._apply_responsive_ui)

        widget = QtWidgets.QWidget()
        self._main_layout = QtWidgets.QHBoxLayout(widget)
        self.setCentralWidget(widget)

        # Sidebar: hit region, controls, keypoints, index, five action buttons.
        self._sidebar = QtWidgets.QWidget()
        self._sidebar.setObjectName('annotationSidebar')
        self._sidebar.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Expanding)
        self._sidebar_layout = QtWidgets.QVBoxLayout(self._sidebar)
        self._sidebar_layout.setContentsMargins(0, 0, 0, 0)

        def add_label(text, parent_layout, relative_size=1.0, bold=False, position=None):
            label = QtWidgets.QLabel(text)
            label.setTextFormat(QtCore.Qt.PlainText)
            label.setWordWrap(True)
            label.setStyleSheet('color: black;')  # Font size is set by QFont, never fixed CSS pixels.
            # Reference text may wrap; its preferred width must not widen the panel.
            policy = QtWidgets.QSizePolicy(QtWidgets.QSizePolicy.Ignored,
                                          QtWidgets.QSizePolicy.Minimum)
            policy.setHeightForWidth(True)
            label.setSizePolicy(policy)
            label.setMinimumWidth(0)
            self._responsive_labels.append((label, relative_size, bold))
            if position is None:
                parent_layout.addWidget(label)
            else:
                parent_layout.addWidget(label, *position)
            return label

        self._hit_title = add_label('Hit Region (Entire Video)', self._sidebar_layout, 1.05, True)
        self.hit_area_combo = QtWidgets.QComboBox()
        self.hit_area_combo.addItem('No hit', 0)
        self.hit_area_combo.addItem('Head', 1)
        self.hit_area_combo.addItem('Torso', 2)
        self.hit_area_combo.addItem('Limbs', 3)
        self.hit_area_combo.setCurrentIndex(-1)
        self.hit_area_combo.setPlaceholderText('Select a hit region')
        self.hit_area_combo.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)
        self.hit_area_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToContents)
        self.hit_area_combo.setMaxVisibleItems(4)
        self._sidebar_layout.addWidget(self.hit_area_combo, 0, QtCore.Qt.AlignLeft)
        self._input_title = add_label('Point interaction', self._sidebar_layout, 1.0, True)
        self.input_mode_combo = QtWidgets.QComboBox()
        self.input_mode_combo.addItem('Add points (A)', 'add')
        self.input_mode_combo.addItem('Edit points (E)', 'edit')
        self.input_mode_combo.setToolTip(
            'Add: place points in order, including overlapping points.\n'
            'Edit: select and drag existing points. Ctrl+click adds an object.\n'
            'D deletes the last point and resumes addition for its replacement.')
        self._sidebar_layout.addWidget(self.input_mode_combo)

        # Keep the reference compact and top-aligned. Extra height belongs to
        # the sidebar, not to the scrollable content (which used to include gaps).
        self._help_scroll = QtWidgets.QScrollArea()
        self._help_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self._help_scroll.setWidgetResizable(True)
        self._help_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self._help_scroll.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        self._help_scroll.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)
        self._help_scroll.setFocusPolicy(QtCore.Qt.NoFocus)
        self._help_scroll.setMinimumHeight(0)
        self._help_scroll.setMinimumWidth(0)
        self._help_scroll.viewport().installEventFilter(self)
        self._help_widget = QtWidgets.QWidget()
        self._help_widget.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        self._help_widget.setMinimumWidth(0)
        self._help_layout = QtWidgets.QVBoxLayout(self._help_widget)
        self._help_layout.setContentsMargins(0, 0, 0, 0)
        self._help_layout.setAlignment(QtCore.Qt.AlignTop)
        # Height is measured explicitly below; do not let layout constraints
        # overwrite that height with a different minimum during a resize.
        self._help_layout.setSizeConstraint(QtWidgets.QLayout.SetNoConstraint)
        self._help_fit_timer = QtCore.QTimer(self)
        self._help_fit_timer.setSingleShot(True)
        self._help_fit_timer.timeout.connect(self._fit_help_content)
        add_label('Controls', self._help_layout, 1.12, True)
        self._control_labels = []
        for text in [
            '1: Body pose  |  2: Polearm (4 points)',
            'Left-drag an existing point to correct it',
            'Click: Fill incomplete points',
            'Ctrl+click: Start another object',
            'Right-drag: Pan  |  Wheel: Zoom',
            'M: Reset view  |  G: Bbox preview',
            'V: Selected point visible / estimated',
            'X: Skip selected / next polearm point',
            'D: Delete last  |  R: Clear body',
            'B / F: Previous / next person',
            'N / P: Next / previous saved image',
            'Ctrl+S: Save  |  S: Save and next',
        ]:
            self._control_labels.append(add_label(text, self._help_layout))
        self._section_spacer = QtWidgets.QSpacerItem(0, 6, QtWidgets.QSizePolicy.Minimum,
                                                   QtWidgets.QSizePolicy.Fixed)
        self._help_layout.addItem(self._section_spacer)
        add_label('Keypoints:', self._help_layout, 1.05, True)
        self._keypoint_grid = QtWidgets.QGridLayout()
        self._keypoint_grid.setContentsMargins(0, 0, 0, 0)
        self._keypoint_grid.setColumnStretch(0, 1)
        self._keypoint_grid.setColumnStretch(1, 1)
        self._keypoint_labels = []
        for i, (name, display_name) in enumerate(zip(KEYPOINT_NAMES, KEYPOINT_NAMES_ZH)):
            # Nose, then adjacent left/right pairs: the annotation order stays 0-16.
            position = (0, 0, 1, 2) if i == 0 else ((i + 1) // 2, (i + 1) % 2)
            label = add_label(f"{i:02d}  {display_name}", self._keypoint_grid,
                              position=position)
            label.setToolTip(f"{i:02d}: {name} / {display_name}")
            self._keypoint_labels.append(label)
        self._help_layout.addLayout(self._keypoint_grid)
        self._help_scroll.setWidget(self._help_widget)
        self._sidebar_layout.addWidget(self._help_scroll, 1)
        self._sidebar_layout.addStretch(0)

        self.label_index = add_label('Open a video or data folder', self._sidebar_layout, 1.0, True)
        self.btn_open_video = QtWidgets.QPushButton('Open or Change Video')
        self.btn_open_folder = QtWidgets.QPushButton('Open or Change Folder')
        self.btn_prev = QtWidgets.QPushButton('Previous Image (P)')
        self.btn_next = QtWidgets.QPushButton('Next Image (N)')
        self.btn_save = QtWidgets.QPushButton('Save and Next Image (S)')
        self._action_buttons = [self.btn_open_video, self.btn_open_folder, self.btn_prev, self.btn_next, self.btn_save]
        for button in self._action_buttons:
            button.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
            self._sidebar_layout.addWidget(button)

        self.viewer = AnnotationWidget()
        self.viewer.setStyleSheet('background-color: black;')
        self.viewer.setMinimumSize(1, 1)
        self.viewer.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        self._main_layout.addWidget(self._sidebar, 0)
        self._main_layout.addWidget(self.viewer, 1)

        self.video_output_root = (Path.cwd() / 'data').resolve()
        self.video_source = None
        self.source_kind = None
        self.frame_idx = 0
        self._opened_sources = {}
        self.repository = None
        self.entries = []
        self.entry_index = -1
        self.viewer.annotationChanged.connect(self.update_index_label)
        self.viewer.interactionChanged.connect(self._sync_interaction_ui)
        self.input_mode_combo.activated[int].connect(self.change_input_mode)
        self.input_mode_combo.activated[int].connect(self._queue_canvas_focus)

        # Connect button events.
        self.btn_open_video.clicked.connect(self.open_video)
        self.btn_open_folder.clicked.connect(self.open_folder)
        self.btn_prev.clicked.connect(self.prev_frame)
        self.btn_next.clicked.connect(self.next_frame)
        self.btn_save.clicked.connect(self.save_and_next)

        self.hit_area_combo.activated[int].connect(self.change_hit_area)
        # Restore canvas focus only after a user action has finished. A zero-delay
        # callback lets the combo popup close before requesting focus.
        self.hit_area_combo.activated[int].connect(self._queue_canvas_focus)
        for button in self._action_buttons:
            button.clicked.connect(self._queue_canvas_focus)
        self._install_annotation_shortcuts()

        self._sync_source_ui()
        self._apply_responsive_ui()


    def _schedule_responsive_ui(self, *_args):
        # Coalesce resize events while the user drags the window edge.
        if hasattr(self, '_ui_resize_timer'):
            self._ui_resize_timer.start()


    def _apply_responsive_ui(self):
        """Scale the existing interface; no change to annotation/export semantics."""
        if not hasattr(self, '_action_buttons'):
            return
        width = max(1, self.centralWidget().width())
        height = max(1, self.centralWidget().height())
        scale = _responsive_ui_scale(width, height)
        self._ui_scale = scale
        sidebar_width = _responsive_sidebar_width(width)
        self._sidebar.setFixedWidth(sidebar_width)
        # The panel should not grow to fit a long line or oversized help text.
        # Preserve adaptive fonts, but size reference text for the bounded panel.
        sidebar_scale = min(scale, sidebar_width / 240.0)
        font = QtGui.QFont(self._base_ui_font)
        font.setPointSizeF(10.0 * sidebar_scale)
        self.setFont(font)
        for label, relative_size, bold in self._responsive_labels:
            label_font = QtGui.QFont(font)
            label_font.setPointSizeF(font.pointSizeF() * relative_size)
            label_font.setBold(bold)
            label.setFont(label_font)
        self.hit_area_combo.setFont(font)
        self.hit_area_combo.view().setFont(font)
        self.input_mode_combo.setFont(font)
        self.input_mode_combo.view().setFont(font)
        metrics = QtGui.QFontMetrics(font)
        padding = max(4, round(8 * sidebar_scale))
        control_height = max(24, metrics.height() + padding)
        self.hit_area_combo.setFixedHeight(control_height)
        self.input_mode_combo.setFixedHeight(control_height)
        for button in self._action_buttons:
            button_font = QtGui.QFont(font)
            available = max(1, sidebar_width - 18)
            while (QtGui.QFontMetrics(button_font).horizontalAdvance(button.text()) > available
                   and button_font.pointSizeF() > 8.0):
                button_font.setPointSizeF(max(8.0, button_font.pointSizeF() - 0.25))
            button.setFont(button_font)
            button.setFixedHeight(control_height)

        margin = max(5, round(8 * sidebar_scale))
        gap = max(3, round(4 * sidebar_scale))
        self._main_layout.setContentsMargins(margin, margin, margin, margin)
        self._main_layout.setSpacing(gap)
        self._sidebar_layout.setSpacing(gap)
        self._help_layout.setSpacing(max(0, round(sidebar_scale)))
        self._keypoint_grid.setVerticalSpacing(max(0, round(sidebar_scale)))
        self._keypoint_grid.setHorizontalSpacing(max(4, round(8 * sidebar_scale)))
        self._section_spacer.changeSize(0, round(6 * sidebar_scale),
                                      QtWidgets.QSizePolicy.Minimum, QtWidgets.QSizePolicy.Fixed)

        # Fit the closed selector to its text, with space for the native arrow.
        # The four saved codes and the manually activated signal are unchanged.
        selector_text = max(metrics.horizontalAdvance(self.hit_area_combo.itemText(i))
                            for i in range(self.hit_area_combo.count()))
        selector_text = max(selector_text,
                            metrics.horizontalAdvance(self.hit_area_combo.placeholderText()))
        selector_width = max(self.hit_area_combo.sizeHint().width(),
                             selector_text + control_height + padding)
        self.hit_area_combo.setFixedWidth(min(self._sidebar.width(), selector_width))
        self._keypoint_grid.invalidate()
        self._help_layout.invalidate()
        self._help_fit_timer.start(0)
        self.viewer.set_ui_scale(scale, font)


    def _fit_help_content(self):
        """Scroll text only, not an expanded blank area below the last row."""
        viewport_width = self._help_scroll.viewport().width()
        if viewport_width <= 0:
            return
        self._help_layout.invalidate()
        needed = self._help_layout.heightForWidth(viewport_width)
        if needed < 0:
            needed = self._help_layout.sizeHint().height()
        needed = max(1, needed, self._help_layout.minimumSize().height())
        # Explicit height also accounts for labels wrapping at smaller widths.
        if self._help_widget.minimumHeight() != needed or self._help_widget.maximumHeight() != needed:
            self._help_widget.setFixedHeight(needed)
        scroll_height = needed + 2 * self._help_scroll.frameWidth()
        if self._help_scroll.maximumHeight() != scroll_height:
            self._help_scroll.setMaximumHeight(scroll_height)
        self._help_layout.activate()


    def eventFilter(self, watched, event):
        # The viewport can narrow when a scrollbar appears; re-measure once
        # Qt has completed the resize, without changing annotation state.
        if (hasattr(self, '_help_fit_timer')
                and watched is self._help_scroll.viewport()
                and event.type() == QtCore.QEvent.Resize):
            self._help_fit_timer.start(0)
        return super().eventFilter(watched, event)


    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._schedule_responsive_ui()


    def showEvent(self, event):
        super().showEvent(event)
        if not self._screen_signal_connected and self.windowHandle() is not None:
            self.windowHandle().screenChanged.connect(self._schedule_responsive_ui)
            self._screen_signal_connected = True
        self._schedule_responsive_ui()


    def _sync_interaction_ui(self, *_args):
        enabled = self.viewer.loaded is not None
        old = self.input_mode_combo.blockSignals(True)
        try:
            index = self.input_mode_combo.findData(self.viewer.interaction_mode)
            self.input_mode_combo.setCurrentIndex(index)
            self.input_mode_combo.setEnabled(enabled)
        finally:
            self.input_mode_combo.blockSignals(old)

    def change_input_mode(self, _index=None):
        action = self.input_mode_combo.currentData()
        if action in ('add', 'edit'):
            self.viewer.set_interaction_mode(action)
        self._focus_canvas()

    def _queue_canvas_focus(self, *_args):
        QtCore.QTimer.singleShot(0, self._focus_canvas)


    def _focus_canvas(self):
        """Return to annotation without stealing focus from a dialog or open combo."""
        if (self.viewer.current_img is not None
                and QtWidgets.QApplication.activeModalWidget() is None
                and QtWidgets.QApplication.activePopupWidget() is None):
            self.viewer.setFocus(QtCore.Qt.OtherFocusReason)


    def keyPressEvent(self, e):
        """Fallback for keys that reach the window (including keypad/Shift variants).

        QShortcut normally consumes registered keys before this method is called;
        both paths share one handler so one press cannot execute an action twice.
        """
        modifiers = e.modifiers()
        blocked = QtCore.Qt.ControlModifier | QtCore.Qt.AltModifier | QtCore.Qt.MetaModifier
        if not (modifiers & blocked):
            if e.isAutoRepeat() and e.key() in self._annotation_shortcuts:
                e.accept()
                return
            if self._handle_annotation_key(e.key()):
                e.accept()
                return
        super().keyPressEvent(e)


    def open_folder(self):
        start = str(self.repository.root) if self.repository else str(self.video_output_root)
        if not os.path.isdir(start):
            start = str(self.video_output_root.parent)
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, 'Open or Change Data Folder', start)
        if folder:
            self.load_folder_path(folder)

    def load_folder_path(self, folder):
        """Keep current data intact until the selected folder is readable."""
        try:
            repository = AnnotationRepository(folder)
            repository.load(repository.entries[0])
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, 'Cannot Open Folder', str(exc))
            return False
        if not self.confirm_unsaved():
            return False
        try:
            repository = AnnotationRepository(folder)  # Include newly saved images.
            index = 0
            current = self.viewer.loaded
            if current is not None and self.repository is not None and self.repository.root == repository.root:
                index = next((i for i, entry in enumerate(repository.entries)
                              if (entry.video, entry.frame) == (current.entry.video, current.entry.frame)), 0)
            loaded = repository.load(repository.entries[index])
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, 'Cannot Open Folder', str(exc))
            return False
        if self.video_source is not None:
            self.video_source.close()
        self.video_source = None
        self.source_kind = 'folder'
        self.repository = repository
        self.entries = repository.entries
        self.entry_index = index
        self.frame_idx = loaded.entry.frame
        self.viewer.load_saved_frame(repository, loaded)
        self._show_hit_value()
        self._sync_source_ui()
        self._focus_canvas()
        if repository.ignored_images:
            QtWidgets.QMessageBox.information(self, 'Some Images Were Skipped',
                f'{len(repository.ignored_images)} image(s) do not use the video_fNNNNNN naming pattern.\n'
                'They were not changed.\n\n' + '\n'.join(repository.ignored_images[:10]))
        if loaded.warnings:
            QtWidgets.QMessageBox.information(self, 'Annotation Source', '\n\n'.join(loaded.warnings))
        return True

    def _show_hit_value(self):
        old = self.hit_area_combo.blockSignals(True)
        try:
            index = self.hit_area_combo.findData(self.viewer.hit_value) if self.viewer.hit_value is not None else -1
            self.hit_area_combo.setCurrentIndex(index)
        finally:
            self.hit_area_combo.blockSignals(old)

    def change_hit_area(self, _index=None):
        if self.viewer.loaded is None:
            self._show_hit_value()
            return
        value = self.hit_area_combo.currentData()
        if value in (0, 1, 2, 3):
            # This remains one label for the entire source video, not an image-level label.
            self.viewer.hit_value = value
            self.update_index_label()

    def update_index_label(self):
        if self.viewer.loaded is None or not self.source_kind:
            self.label_index.setText('Open a video or data folder')
            self.label_index.setToolTip(f'Video output: {self.video_output_root}')
            self.btn_prev.setEnabled(False)
            self.btn_next.setEnabled(False)
            return
        entry = self.viewer.loaded.entry
        dirty = ' *' if self.viewer.has_unsaved_changes() else ''
        if self.source_kind == 'video':
            self.label_index.setText(f'VIDEO: {entry.video}\n'
                                     f'Frame: {self.frame_idx+1} / {self.video_source.total_frames}{dirty}')
            previous, following = self.frame_idx > 0, self.frame_idx+1 < self.video_source.total_frames
        else:
            self.label_index.setText(f'FOLDER: {self.entry_index+1} / {len(self.entries)}{dirty}\n'
                                     f'{entry.image_path.name}')
            previous, following = self.entry_index > 0, self.entry_index+1 < len(self.entries)
        info = (f'Data folder: {self.repository.root}\n'
                f'Image: {entry.image_path}\nOriginal frame index: {entry.frame} (zero-based)')
        if self.repository.last_backup:
            info += f'\nLast backup: {self.repository.last_backup}'
        self.label_index.setToolTip(info)
        self.btn_open_video.setToolTip(f'Video annotation output: {self.video_output_root}')
        self.btn_open_folder.setToolTip('Open data/, images/, or a project containing data/images/. ZIP files must be extracted first.')
        self.btn_prev.setEnabled(previous)
        self.btn_next.setEnabled(following)

    def _go_to(self, index, prompt=True):
        if self.repository is None or not self.source_kind:
            return False
        limit = self.video_source.total_frames if self.source_kind == 'video' else len(self.entries)
        if not 0 <= index < limit:
            return False
        if prompt and not self.confirm_unsaved():
            return False
        try:
            if self.source_kind == 'video':
                image = self.video_source.read(index)
                entry = self.video_source.entry(self.repository.root, index)
                loaded = self.repository.load(entry, image)
            else:
                loaded = self.repository.load(self.entries[index])
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, 'Cannot Read Frame or Labels',
                                          f'{exc}\nThe current image and its index remain unchanged.')
            return False
        if self.source_kind == 'folder':
            self.entry_index = index
        self.frame_idx = loaded.entry.frame
        self.viewer.load_saved_frame(self.repository, loaded)
        self._show_hit_value()
        self.update_index_label()
        self._focus_canvas()
        return True

    def next_frame(self):
        index = self.frame_idx if self.source_kind == 'video' else self.entry_index
        return self._go_to(index+1)

    def prev_frame(self):
        index = self.frame_idx if self.source_kind == 'video' else self.entry_index
        return self._go_to(index-1)

    def save_only(self):
        if QtWidgets.QApplication.activeModalWidget() or QtWidgets.QApplication.activePopupWidget():
            return False
        success = self.viewer.save_label()
        self.update_index_label()
        self._focus_canvas()
        return success

    def save_and_next(self):
        if self.save_only():
            index = self.frame_idx if self.source_kind == 'video' else self.entry_index
            self._go_to(index+1, prompt=False)

    def confirm_unsaved(self):
        if not self.viewer.has_unsaved_changes():
            return True
        answer = QtWidgets.QMessageBox.question(self, 'Unsaved Changes',
            'Annotations or the video-wide hit-region label have changed. Save before continuing?\n'
            'Save writes the changes with backups. Discard restores the last loaded/saved values.\n'
            'Cancel stays on the current image.',
            QtWidgets.QMessageBox.Save | QtWidgets.QMessageBox.Discard | QtWidgets.QMessageBox.Cancel,
            QtWidgets.QMessageBox.Cancel)
        if answer == QtWidgets.QMessageBox.Save:
            return self.viewer.save_label()
        if answer == QtWidgets.QMessageBox.Discard:
            self.viewer.discard_changes()
            self._show_hit_value()
            return True
        return False

    def closeEvent(self, event):
        if self.confirm_unsaved():
            if self.video_source is not None:
                self.video_source.close()
            event.accept()
        else:
            event.ignore()

    def _install_annotation_shortcuts(self):
        self._annotation_shortcuts = {}
        for key in (QtCore.Qt.Key_1, QtCore.Qt.Key_2, QtCore.Qt.Key_A, QtCore.Qt.Key_E,
                    QtCore.Qt.Key_X, QtCore.Qt.Key_V,
                    QtCore.Qt.Key_G, QtCore.Qt.Key_D, QtCore.Qt.Key_R,
                    QtCore.Qt.Key_M, QtCore.Qt.Key_S, QtCore.Qt.Key_N,
                    QtCore.Qt.Key_P, QtCore.Qt.Key_B, QtCore.Qt.Key_F):
            shortcut = QtWidgets.QShortcut(QtGui.QKeySequence(key), self)
            shortcut.setContext(QtCore.Qt.WindowShortcut)
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(lambda k=key: self._handle_annotation_key(k))
            self._annotation_shortcuts[key] = shortcut
        self._save_shortcut = QtWidgets.QShortcut(QtGui.QKeySequence('Ctrl+S'), self)
        self._save_shortcut.setContext(QtCore.Qt.WindowShortcut)
        self._save_shortcut.setAutoRepeat(False)
        self._save_shortcut.activated.connect(self.save_only)

    def _handle_annotation_key(self, key):
        if (QtWidgets.QApplication.activeModalWidget() is not None
                or QtWidgets.QApplication.activePopupWidget() is not None):
            return False
        if key in (QtCore.Qt.Key_1, QtCore.Qt.Key_2):
            self.viewer.set_annotation_mode(1 if key == QtCore.Qt.Key_1 else 2)
        elif key == QtCore.Qt.Key_A:
            self.viewer.set_interaction_mode('add')
        elif key == QtCore.Qt.Key_E:
            self.viewer.set_interaction_mode('edit')
        elif key == QtCore.Qt.Key_X:
            self.viewer.skip_polearm_point()
        elif key == QtCore.Qt.Key_V:
            self.viewer.toggle_selected_visibility()
        elif key == QtCore.Qt.Key_G:
            self.viewer.cycle_bbox_preview()
        elif key == QtCore.Qt.Key_D:
            self.viewer.delete_last_point()
        elif key == QtCore.Qt.Key_R:
            self.viewer.clear_points()
        elif key == QtCore.Qt.Key_M:
            self.viewer.reset_view()
        elif key == QtCore.Qt.Key_S:
            self.save_and_next()
        elif key == QtCore.Qt.Key_N:
            self.next_frame()
        elif key == QtCore.Qt.Key_P:
            self.prev_frame()
        elif key == QtCore.Qt.Key_B:
            self.viewer.switch_person(-1)
        elif key == QtCore.Qt.Key_F:
            self.viewer.switch_person(+1)
        else:
            return False
        self._focus_canvas()
        return True


    def _sync_source_ui(self):
        is_video = self.source_kind == 'video'
        unit = 'Frame' if is_video else 'Image'
        self.btn_prev.setText(f'Previous {unit} (P)')
        self.btn_next.setText(f'Next {unit} (N)')
        self.btn_save.setText(f'Save and Next {unit} (S)')
        title = f'PolearmMark: Pose and Polearm Annotation Tool [{APP_REVISION}]'
        self.setWindowTitle(title + (' - Video' if is_video else ' - Saved Images')
                            if self.source_kind else title)
        help_texts = [
            '1: Body COCO17  |  2: Polearm 4 points',
            'A: Add points  |  E: Edit / drag',
            'Add: click points in the shown order',
            'Edit: drag points; Ctrl+click to add',
            'D: Delete last, then click to refill',
            'R: Clear body  |  B / F: Person',
            'Shift+click: Estimated polearm point',
            'X: Skip point; one hand: skip absent grip',
            'V: Selected point visible / estimated',
            'Right-drag: Pan  |  Wheel: Zoom',
            'M: Reset  |  G: Box  |  N / P: Navigate',
            'Ctrl+S: Save  |  S: Save and next',
        ]
        for label, text in zip(self._control_labels, help_texts):
            label.setText(text)
        self.hit_area_combo.setEnabled(self.viewer.loaded is not None)
        self.btn_save.setEnabled(self.viewer.loaded is not None)
        self._sync_interaction_ui()
        self._schedule_responsive_ui()
        self.update_index_label()


    def open_video(self):
        start = str(self.video_source.path.parent) if self.video_source else str(self.video_output_root / 'videos')
        if not os.path.isdir(start):
            start = str(self.video_output_root.parent)
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, 'Open or Change Video', start,
            'Video Files (*.mp4 *.avi *.mov *.mkv *.m4v *.webm);;All Files (*)')
        if path:
            self.load_video_path(path)


    def load_video_path(self, path):
        """Preflight a video, confirm pending changes, then replace the source."""
        source = None
        try:
            source = VideoSource(path)
            repository = AnnotationRepository(self.video_output_root, for_video=True)
            # When returning from its saved images, resume the corresponding frame.
            target = 0
            current = self.viewer.loaded
            if (current is not None and self.repository is not None
                    and self.repository.root == repository.root
                    and current.entry.video == source.video
                    and current.entry.frame < source.total_frames):
                target = current.entry.frame
            frame = source.read(target)
            repository.load(source.entry(repository.root, target), frame)
            identity = (str(repository.root), source.video)
            realpath = os.path.normcase(str(source.path))
            previous = self._opened_sources.get(identity)
            if previous is not None and previous != realpath:
                answer = QtWidgets.QMessageBox.warning(
                    self, 'Duplicate Video Name',
                    'A different video with this base name was opened in this session.\n'
                    'Output names would collide. Rename different videos before annotating.\n'
                    'Open it anyway?', QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                    QtWidgets.QMessageBox.No)
                if answer != QtWidgets.QMessageBox.Yes:
                    source.close()
                    return False
            if not self.confirm_unsaved():
                source.close()
                return False
            # Saving the old source may just have changed these same files.
            repository = AnnotationRepository(self.video_output_root, for_video=True)
            loaded = repository.load(source.entry(repository.root, target), frame)
        except Exception as exc:
            if source is not None:
                source.close()
            QtWidgets.QMessageBox.warning(self, 'Cannot Open Video', str(exc))
            return False
        if self.video_source is not None:
            self.video_source.close()
        self.video_source = source
        self.source_kind = 'video'
        self.repository = repository
        self.entries = []
        self.entry_index = -1
        self.frame_idx = target
        self._opened_sources[identity] = realpath
        self.viewer.load_saved_frame(repository, loaded)
        self._show_hit_value()
        self._sync_source_ui()
        self._focus_canvas()
        if loaded.warnings:
            QtWidgets.QMessageBox.information(self, 'Annotation Source', '\n\n'.join(loaded.warnings))
        return True

def main():
    QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_EnableHighDpiScaling, True)
    QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_UseHighDpiPixmaps, True)
    if hasattr(QtGui.QGuiApplication, 'setHighDpiScaleFactorRoundingPolicy'):
        QtGui.QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
            QtCore.Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QtWidgets.QApplication(sys.argv)
    win = MainWindow()
    win.show()
    if len(sys.argv) > 1:
        source_path = Path(sys.argv[1]).expanduser()
        if source_path.is_dir():
            QtCore.QTimer.singleShot(0, lambda: win.load_folder_path(str(source_path)))
        elif source_path.suffix.lower() == '.zip':
            QtCore.QTimer.singleShot(0, lambda: QtWidgets.QMessageBox.information(
                win, 'Extract ZIP First', 'Extract data.zip first, then open the extracted data folder.'))
        else:
            QtCore.QTimer.singleShot(0, lambda: win.load_video_path(str(source_path)))
    return app.exec_()


if __name__ == '__main__':
    sys.exit(main())
