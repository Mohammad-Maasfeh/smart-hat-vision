# Step 2: datasets, splits, QU photo tool

Goal: clean, balanced, documented data for both heads, the 90/10 split, and a tool to take our QU
photos. Follow CLAUDE.md (data rules, privacy). Settings come from `config/data.yaml`.

Heads and classes:
- stairs: `up`, `down`, `none`
- place:  `corridor`, `elevator`, `classroom`, `office`, `bathroom`, `other`

1. MIT Indoor 67 (the old MIT .tar link is dead):
   - Already downloaded and checked: the Hugging Face mirror `Voxel51/IndoorSceneRecognition`
     (public, MIT licence, about 2.6 GB). MIT lives on D:, reached through the junction
     `data/raw/mit_indoor67` (= `mit_dir` in `config/data.yaml`; read it from there, never copy it).
     If it is missing (another laptop), run `python scripts/00_mit_full.py` (downloads + checks;
     it sets `HF_HOME` to `hf_home` from the config so nothing big lands on C:).
   - It is in FiftyOne format: read `samples.json` with plain `json` (no need to install fiftyone);
     each sample has the image `filepath` and its class in `ground_truth` -> `label`. Print the
     67 class names with counts. If the download or the format fails, stop and tell me (fallback:
     the original `indoorCVPR_09.tar` from Academic Torrents, which I would download by hand).
   - place head: `corridor`, `elevator`, `classroom`, `office`, `bathroom` from the classes with
     those meanings (check exact spelling). `other` = an even mix of about 8 other classes a student
     meets on campus (for example lobby, library, computerroom, meeting_room, waitingroom,
     stairscase, laboratorywet, auditorium; use what exists).
   - stairs `none` = a mix of corridor, lobby, office, classroom, elevator images. Never stairscase.

2. Stairs `up` / `down` from `data/raw/stairs_mendeley/` and every subfolder of
   `data/raw/stairs_roboflow/` (already extracted in the project; more sets may be added later):
   - read whatever label format is there (Pascal VOC XML, YOLO txt, COCO JSON, or class folders)
   - Roboflow exports come with their own train/valid/test folders: MERGE them all and ignore their
     split (we make our own 90/10). Their images are 640x640 stretched; that is fine, keep them.
   - ignore the generic class `Stairs` (no direction). Turn the rest into ONE image label:
     only upstair boxes -> `up`, only downstair boxes -> `down`, both or neither -> drop
   - report how many images each source gave per class

2b. The 322 Roboflow images labelled only `Stairs` (no direction) are worth saving: write
   `scripts/06_label_stairs.py`, a tiny tool that shows each of them full screen and waits for a key:
   `u` = up, `d` = down, `n` = not usable, `b` = back, `q` = quit and save. It saves to
   `data/raw/stairs_manual_labels.csv` (file, label) and resumes where it stopped. Images we label
   `u` / `d` join the `up` / `down` classes with `source=roboflow_manual`. (A person needs about
   10 minutes for all 322.) Same tool option `--mit-stairscase` for MIT's stairscase class later.
   Note: the Roboflow katti set re-uses about 140 Mendeley images under new names, so the
   near-duplicate removal below matters.

3. Cleaning, per class:
   - drop unreadable files and images whose short side is under `min_short_side_px`
   - drop near-duplicates with imagehash phash (distance <= `phash_max_distance`), also across sources
   - resize so the long side is `long_side_px`, save JPEG to `data/processed/<head>/<class>/`
   - cap each class at `cap_per_class`, random with `seed`

4. Splits as CSV manifests (no file copies): `data/processed/<head>_manifest.csv` with columns
   `path,label,source,place,split`:
   - public data: **90 % train / 10 % test**, stratified, seed 42; then **10 % of train -> val**
   - no near-duplicate pair split across train and test
   - QU photos in `data/qu_photos/<head>/<class>/<place>_<nnn>.jpg` (none yet is fine): split BY
     PLACE with `config/qu_split.yaml`, `source=qu`; places not listed there -> `test`
   - `scripts/05_make_splits.py` must be re-runnable: when QU photos arrive we just run it again

5. `scripts/10_capture_qu.py` (QU photo tool):
   - asks for head, class and place name (for example `stairs`, `up`, `bldgC07_stairA`)
   - live preview at the resolution from config/app.yaml; SPACE starts/stops saving one frame every
     0.5 s into `data/qu_photos/<head>/<class>/<place>_<nnn>.jpg`, numbering continues
   - count on screen; `q` quits; prints the privacy reminder (no faces, bathrooms only empty)

6. `results/dataset_report.md`: counts per head, class, source and split; what was dropped and why;
   one sample grid per head (`results/samples_stairs.jpg`, `results/samples_place.jpg`, 8 images
   per class) so we can spot label mistakes. Fill `docs/datasets.md` (counts, date downloaded).

Show me the report and the two sample grids.
