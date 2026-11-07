# Places365 validation set (small, 256 px): download check

- date: 2026-11-03
- folder: `data\raw\places365` (places365_dir in config/data.yaml)
- source: http://places2.csail.mit.edu/ (downloaded with torchvision.datasets.Places365, split="val", small=True)
- photos listed: 36500 in 365 categories; files in val_256/: 36500
- categories we use: opened OK 900, missing 0, broken 0

| Places365 category | goes to | listed | opened OK |
|---|---|---|---|
| corridor | corridor | 100 | 100 |
| elevator/door | elevator | 100 | 100 |
| elevator_lobby | elevator | 100 | 100 |
| classroom | classroom | 100 | 100 |
| lecture_room | classroom | 100 | 100 |
| office | office | 100 | 100 |
| office_cubicles | office | 100 | 100 |
| bathroom | bathroom | 100 | 100 |
| staircase | stairs labelling tool (06) | 100 | 100 |

PLACES365: PASS, every photo we use is there and opens.