# Dataset report

Date: 2026-11-03. Built with `scripts/04_build_dataset.py` and `scripts/05_make_splits.py`; settings in `config/data.yaml`.

Rules: every photo EXIF-rotated, made 3-channel RGB, shrunk to a long side of 640 px (never enlarged), saved as JPEG quality 95; photos with a short side under 200 px dropped. Caps: stairs 450 per class ("none" = size of the larger of up/down), place 250 per class. Public split 90 / 10 train/test (stratified, seed 42, grouped by dup_group), then 10 % of train -> val. QU photos split by place.

Hand labels (`data/raw/stairs_manual_labels.csv`): none yet.

## Stairs head (864 photos)

### Photos per class and split

| class | train | val | test | public total | QU train | QU test |
|---|---|---|---|---|---|---|
| up | 282 | 31 | 35 | 348 | 0 | 0 |
| down | 136 | 16 | 16 | 168 | 0 | 0 |
| none | 282 | 31 | 35 | 348 | 0 | 0 |
| **total** | 700 | 78 | 86 | 864 | 0 | 0 |

### Photos per class and source

| class | mendeley | mit | roboflow_katti | total |
|---|---|---|---|---|
| up | 268 | 0 | 80 | 348 |
| down | 161 | 0 | 7 | 168 |
| none | 0 | 348 | 0 | 348 |

### Dropped, and why

"-" = no usable class yet. Full list: `data/processed/stairs_dropped.csv`.

| reason | up | down | none | - | total |
|---|---|---|---|---|---|
| both up and down boxes | 0 | 0 | 0 | 4 | 4 |
| duplicate | 37 | 137 | 4 | 0 | 178 |
| label conflict | 1 | 1 | 0 | 0 | 2 |
| no direction | 0 | 0 | 0 | 322 | 322 |
| no label file | 0 | 0 | 0 | 3 | 3 |
| over the cap | 0 | 0 | 513 | 0 | 513 |
| too small | 0 | 0 | 1 | 0 | 1 |

### Duplicates

- 125 duplicate groups with 2 or more copies; 178 extra copies dropped, one copy per group kept (Mendeley / MIT original first).
- matched by file-name stem ("<stem>_output"): 89; by picture only (phash distance <= 4, also mirrored copies): 89.
- every dup_group is in ONE split only: PASS.

### Label conflicts (all copies dropped)

- stairs_00918: `data/raw/stairs_mendeley/Staircase Dataset/2452326566_output.jpg` = up; `data/raw/stairs_roboflow/katti/test/2452326566_output_jpg.rf.d629f1891be09905b1b144cd04d235ea.jpg` = down

### Rejected in the review (0)

- none

### Too small or unreadable

- none: `data/raw/mit_indoor67/data/data_10/cpg_corridor.jpg` (too small: 191x191)

### Class weights for step 3 (from the train split)

| class | train photos | weight |
|---|---|---|
| up | 282 | 0.83 |
| down | 136 | 1.72 |
| none | 282 | 0.83 |

### Sample grid (8 random photos per class)

![stairs samples](samples_stairs.jpg)

## Place head (1018 photos)

### Photos per class and split

| class | train | val | test | public total | QU train | QU test |
|---|---|---|---|---|---|---|
| corridor | 203 | 22 | 25 | 250 | 0 | 0 |
| elevator | 81 | 9 | 10 | 100 | 0 | 0 |
| classroom | 91 | 11 | 11 | 113 | 0 | 0 |
| office | 87 | 10 | 11 | 108 | 0 | 0 |
| bathroom | 160 | 17 | 20 | 197 | 0 | 0 |
| other | 202 | 23 | 25 | 250 | 0 | 0 |
| **total** | 824 | 92 | 102 | 1018 | 0 | 0 |

### Photos per class and source

| class | mit | total |
|---|---|---|
| corridor | 250 | 250 |
| elevator | 100 | 100 |
| classroom | 113 | 113 |
| office | 108 | 108 |
| bathroom | 197 | 197 |
| other | 250 | 250 |

### Dropped, and why

"-" = no usable class yet. Full list: `data/processed/place_dropped.csv`.

| reason | corridor | elevator | classroom | office | bathroom | other | total |
|---|---|---|---|---|---|---|---|
| duplicate | 2 | 1 | 0 | 1 | 0 | 8 | 12 |
| over the cap | 93 | 0 | 0 | 0 | 0 | 900 | 993 |
| too small | 1 | 0 | 0 | 0 | 0 | 4 | 5 |

### Duplicates

- 12 duplicate groups with 2 or more copies; 12 extra copies dropped, one copy per group kept (Mendeley / MIT original first).
- matched by file-name stem ("<stem>_output"): 0; by picture only (phash distance <= 4, also mirrored copies): 12.
- every dup_group is in ONE split only: PASS.

### Label conflicts (all copies dropped)

- none

### Rejected in the review (0)

- none

### Too small or unreadable

- other: `data/raw/mit_indoor67/data/data_5/KFC_Interior_1.jpg` (too small: 130x96)
- other: `data/raw/mit_indoor67/data/data_5/KFC_Interior_2.jpg` (too small: 130x96)
- corridor: `data/raw/mit_indoor67/data/data_10/cpg_corridor.jpg` (too small: 191x191)
- other: `data/raw/mit_indoor67/data/data_11/gimnasio_26_17_altavista.jpg` (too small: 252x165)
- other: `data/raw/mit_indoor67/data/data_11/gimnasio_24_15_altavista.jpg` (too small: 350x199)

### Class weights for step 3 (from the train split)

| class | train photos | weight |
|---|---|---|
| corridor | 203 | 0.68 |
| elevator | 81 | 1.70 |
| classroom | 91 | 1.51 |
| office | 87 | 1.58 |
| bathroom | 160 | 0.86 |
| other | 202 | 0.68 |

### Sample grid (8 random photos per class)

![place samples](samples_place.jpg)
