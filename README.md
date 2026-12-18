# PolearmMark
A video annotation tool for Polearm such as Da-Qiang competitions, designed based on ancient Chinese martial arts texts.
PolearmMark.py - Unified video annotation and saved-image label editing.

Files
  PolearmMark.py Original user-supplied source, unchanged
  requirements.txt Direct runtime dependencies
  PolearmMark_English_User_Manual.docx English manual

Installation (run from the project folder)
  python -m pip install --upgrade pip
  python -m pip install -r requirements.txt
  python PolearmMark.py

Run:     python PolearmMark.py
Optional: python PolearmMark.py "/data"  (or a video path)

Requirements are derived from imports in the supplied source. Standard-library modules are included with Python. pip installs transitive package dependencies.
PyQt5 is constrained to the 5.15 series or later within PyQt5 because the source uses the Qt 5.15 QComboBox placeholder API. Other packages are resolved for the active interpreter. This is an installation dependency list, not a frozen record of the author's Windows environment.

The opencv-python distribution matches the supplied source's installation instructions. Install only one OpenCV distribution in a given environment.
OpenCV's documentation also describes the headless variant for applications that use their own PyQt interface; choose one variant rather than combining them.

Two entry buttons, one canvas, unchanged COCO17 / four-point CSV and YOLO formats.
VIDEO: new annotations, original sequential clicking, previous/next video frame.
FOLDER: saved images, drag existing points, Ctrl+click starts an additional object.
1 / 2: body / spear; right-drag: pan; wheel: zoom; B / F: previous/next person.
D: delete last; R: clear body; X: skip spear point; G: bbox; M: reset view.
Shift+click: estimate spear point. In FOLDER, V toggles a selected point v=1/2.
Ctrl+S: save and stay. S: save and next. N / P: next / previous source item.
Hit region (0-3) is VIDEO-WIDE and is saved together with the other edits.

Video output: data/ beneath the working directory at program launch.
Folder editing: the selected data/ folder (or images/ / project/data/images/).
Switching to a folder never changes the video output root.
Images use {video}_f{zero_based_frame:06d}.jpg, preserving original identifiers.
Existing images are read-only in either source; new video frames are exported once.
No browsing/no-op save rewrites labels. Only changed annotation groups are saved.
Original changed files are backed up under data/_annotation_backups/ before writes.
Caught write failures trigger rollback; power-loss multi-file atomicity is NOT guaranteed.
Source changes by another process stop saving; do not edit one dataset concurrently.
Unfinished point lists are not silently converted into missing/negative annotations.
Legacy spear3 CSV is read without modifying the old file. No tracking or auto-pairing.
Use unique video base names. Same-name checks cover this session, not a global registry.
Requires Python 3.9+ and a local graphical desktop for PyQt5.

Support: hungming.cs13@nycu.edu.tw
