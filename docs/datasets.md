# Datasets and provenance

Keep this table updated. The course grades data provenance and privacy.
Counts and every dropped photo with its reason: results/dataset_report.md.
"Images used" below = build of 2026-11-11 (data round 2 after the team reviews, plus our QU photos; only photos the team
checked and kept). The first-run counts (build of 2026-11-03) are in git commit 3fbbb17.

| Dataset | Used for | URL | Licence | Date downloaded | Images used (after cleaning and team review) |
|---|---|---|---|---|---|
| MIT Indoor 67 (Quattoni and Torralba, CVPR 2009), via Hugging Face mirror Voxel51/IndoorSceneRecognition | place head; stairs `none` | https://web.mit.edu/torralba/www/indoor.html , https://huggingface.co/datasets/Voxel51/IndoorSceneRecognition | research use only, no licence (the mirror's "MIT" card is not from the authors): the photos are not shared, `scripts/1_data/01_mit_full.py` downloads them | 2026-11-03 (full, 15 620 images, all open; kept on D:, see `mit_dir` in config/data.yaml) | 1 514: place 1 011 (corridor 232, elevator 70, classroom 112, office 103, bathroom 190, other 304 from 8 classes); stairs `none` 435 (from corridor, office, classroom, elevator, bathroom; same photos as the place head may use); stairs hand labels from "stairscase" 68 (up 63, down 5) |
| Staircase Dataset (Mendeley) | stairs `up` / `down` | https://data.mendeley.com/datasets/7m97gp4yz9/2 | CC BY 4.0 (https://doi.org/10.17632/7m97gp4yz9.2); shared in the GitHub Release (dataset zip) | included in the project zip (before 2026-11-03) | 375 of 502: up 238, down 137 (flipped or recoloured copies, label conflicts and 23 photos the team rejected removed) |
| Roboflow "Stairs" (katti), 516 images | stairs `up` / `down` | https://universe.roboflow.com/katti/stairs-5yily | CC BY 4.0; shared in the GitHub Release (dataset zip) | included in the project zip (before 2026-11-03) | 119 of 516: up 117, down 2 (55 with the dataset's direction + 64 of the 322 without direction, hand-labelled; copies of Mendeley or of each other removed; 4 with both directions) |
| Roboflow "up-down" v1 (StaircaseClassify), 1 523 images in folder format (`upstair` / `downstair`); exported 2023-12-22, 640x640 stretched, 3 versions of every train photo (brightness +-25 %, salt-and-pepper noise on 5 % of pixels). Mostly the same photos as Mendeley (same file stems) | stairs `up` / `down` | https://universe.roboflow.com/staircaseclassify/up-down | CC BY 4.0 | 2026-11-03 (by the team, from Roboflow) | 0 new: every photo is a copy of a Mendeley photo (kept as Mendeley); used only to check the labels |
| Places365 validation set, small 256x256 (Zhou et al., "Places: A 10 Million Image Database for Scene Recognition", TPAMI 2017), 36 500 photos, 100 per category | place head: corridor <- corridor; elevator <- elevator/door + elevator_lobby; classroom <- classroom + lecture_room; office <- office + office_cubicles; bathroom <- bathroom. Stairs labelling tool: staircase | http://places2.csail.mit.edu/ (downloaded with `torchvision.datasets.Places365(split="val", small=True, download=True)`) | non-commercial research and education only (Places terms of use); photos belong to their owners; not shared ("You will NOT distribute the above images"), `scripts/1_data/02_places365.py` downloads them | 2026-11-03 (kept on D:, junction data/raw/places365; all 900 photos of the 9 categories open, results/dataset_check_places365.md) | 488: place 464 (corridor 78, elevator 22, classroom 141, office 138, bathroom 85); stairs hand labels from "staircase" 24 (up 19, down 5) |
| QU photos (ours), Qatar University buildings | both heads; split BY PLACE (config/qu_split.yaml): stairs 6 staircases + 4 rooms train, 5 staircases + 10 rooms test; place 4 rooms train, 11 test | taken by the team with the hat webcam (Windows Camera app, 1920x1080, resized to 1280x720); original file names in data/qu_photos/qu_photos_map.csv; one row per place: docs/qu_places_stairs.jpg, docs/qu_places_place.jpg | ours; not in git, shared in the GitHub Release (dataset zip) except the 18 photos in which a person can be seen (data/qu_photos/not_shared.csv) | taken 2026-11-04, 05 and 11 | 248 photos in 25 places (1 more dropped: recognisable face). After cleaning (7 near-copies of a shot seconds earlier dropped): stairs 233 (up 59, down 55, `none` 119 = the corridor / classroom / bathroom / elevator photos without stairs in view); place 130 (corridor 50, classroom 62, bathroom 16, elevator 2; no office: no permission; no "other"). The team took and sorted them, so they count as checked. The bathroom (bathA) was empty and the team had permission |
| QU videos (ours), Qatar University buildings: coming | both heads; new places only, split BY PLACE: of the new places of a class every 3rd goes to a new **final** test set (about 1/3) that nobody looks at or scores before the end, the others to train (config/qu_split.yaml, written by scripts/1_data/05_frames_from_video.py) | short hat-camera videos `data/qu_videos/<place>_<class>.mp4`; 2 frames per second at 1280x720 into data/qu_photos/<head>/<class>/<place>_<nnn>.jpg; frames with a person (YOLO11n) and near-copies (same rules as the build) dropped; one row per video in data/qu_photos/qu_videos_map.csv | ours (videos and frames stay on the team's laptops, not in git) | not yet taken (script ready 2026-11-15) | - |

Ready models (not trained by us):

| Model | Used for | Source | Licence |
|---|---|---|---|
| YOLO11n (COCO) | obstacles | Ultralytics | AGPL-3.0 |
| DINOv2 ViT-S/14 (frozen, 384 features) | features for both heads, the model of the live app since 2026-11-17 (an SVM per head on top) | Meta, https://github.com/facebookresearch/dinov2 (code via torch.hub, weights https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth), downloaded 2026-11-17 by `scripts/2_training/13_export_models.py`; paper: Oquab et al., "DINOv2: Learning Robust Visual Features without Supervision", arXiv:2304.07193 (2023) | Apache-2.0, code and weights. Checked 2026-11-17: the README says "DINOv2 code and model weights are released under the Apache License 2.0"; the repository's LICENSE file is the Apache License 2.0; MODEL_CARD.md and the Hugging Face card (facebook/dinov2-small) say Apache 2.0. (The non-commercial licences on that page are for other models: Cell-DINO, XRay-DINO.) |
| ResNet-18 (ImageNet) | the comparison models: SVM on its frozen features and the fine-tuned ResNet-18 (the live app's model until 2026-11-16) | torchvision | BSD-3-Clause (torchvision) |

Labels we added ourselves: **AI-assisted labelling, human-verified.** Claude (Anthropic's AI assistant)
looked at every photo of the stairs labelling pool (322 Roboflow "Stairs" without direction, 155 MIT
"stairscase", 100 Places365 "staircase") and suggested up / down / not usable, and gave a verdict on the
135 step-3 suspects (label right, wrong label, bad photo, recognisable face; the 18 judged wrong were
removed). Where Claude and the first-run stairs model disagreed, the label is marked `unsure`. Photos
Claude called "not usable" are simply left out. Then the team checked EVERY photo of the built data set
(public and pool photos alike) directly in the class folders `data/processed/<head>/<class>/`, moving
wrong ones into the `_wrong` subfolder; those go to `data/processed/rejected.csv` ("team review",
with their whole duplicate group) and every photo left counts as human-confirmed. Who decided each
pool label is saved in the `decided_by` column of `data/raw/stairs_manual_labels.csv`
(claude_suggested, human_confirmed, human_rejected, human_labelled).

Team review, 2026-11-07 (`scripts/1_data/10_team_review.py`): 2 985 photos checked, 483 moved to `_wrong`
(elevator 206, office 65, classroom 60, other 46, corridor 40, bathroom 19, down 19, none 15, up 13),
plus 75 copies / near-copies of them; 2 502 kept. Places365 lost the most: 177 of its 199 "elevator"
photos (elevator/door 86 of 99, elevator_lobby 91 of 100: mostly front doors, door close-ups, corridors
and hotel lobbies without a visible elevator), 335 of 799 photos overall; MIT place photos lost 101 of
1 112. Claude's pool labels: 162 of the 166 in the data set confirmed, 4 rejected (all "down").
Since then `count_claude_suggested: false` and `only_checked_photos: true` (config/data.yaml): only
labels and photos a human checked are used.
Team review 2, 2026-11-08: the team also rejected 6 doubtful "down" labels by Claude (MIT N24, N28, S28,
N457075, N457078, Places365 00009910; reason "team review 2"). Claude's pool labels in the data set: 156 of
166 confirmed, 10 rejected (all "down").

Removed broken files: `results/removed_files.md` (3 Mendeley images without a label file, deleted 2026-11-03).

Privacy: bathrooms only when empty and with permission. The photos are not in git; the GitHub Release shares
our QU photos without the 18 in which a person can be seen (data/qu_photos/not_shared.csv, checked 2026-12-05
with YOLO11n, a face detector and by eye).
