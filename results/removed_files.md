# Removed files (broken data clean-up)

Date: 2026-11-03. Scanned: every file inside the project folder (5 563 files, 4 437 images fully decoded
with Pillow), NOT `.git/` and `.venv/`, and NOT through the junctions `data/raw/mit_indoor67` and
`data/raw/places365` (those files live on D: and were not touched; MIT and Places365 were checked
separately, see `dataset_check_full.md` and `dataset_check_places365.md`: no broken files).

Looked for: (1) empty files, (2) image files that do not open, (3) images without a label file where a
label is needed (the stairs sets: Pascal VOC `.xml`, YOLO `.txt` or the class folder name).

## Deleted (3)

| file | problem |
|---|---|
| `data/raw/stairs_mendeley/Staircase Dataset/4762434263_output.jpg` | stairs image without a label file (no `.xml`; no copy in another set) |
| `data/raw/stairs_mendeley/Staircase Dataset/5865728587_output.jpg` | stairs image without a label file (no `.xml`; no copy in another set) |
| `data/raw/stairs_mendeley/Staircase Dataset/5923879012_output.jpg` | stairs image without a label file (no `.xml`; no copy in another set) |

These three were never used for training (step 2 already dropped them as "no label file").
Mendeley now has 502 images instead of 505.

## Image files that do not open: none

All 4 437 images in the project open (data/raw stairs sets, data/processed, results).

## Empty files kept on purpose (19, not deleted)

| files | why they are empty |
|---|---|
| 15 x `.gitkeep` (`data/processed/`, `data/raw/`, `models/`, `results/`, `scripts/`, `tests/`, and the 9 class folders in `data/qu_photos/`) | placeholders so git keeps these (otherwise empty) folders; deleting them would remove the QU photo folder layout from the repo |
| `src/__init__.py`, `src/app/__init__.py`, `src/models/__init__.py`, `src/scratch/__init__.py` | mark the folders as Python packages (`from src.app.config import ...`) |
