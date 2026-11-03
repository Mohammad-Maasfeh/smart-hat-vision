# Downloads

Already included and extracted: `stairs_mendeley/` and `stairs_roboflow/katti/`. Claude Code
downloads MIT Indoor 67 itself. The second Roboflow set is optional. Keep each dataset in its own folder, extracted, as received.

| Folder | Dataset | Link | Who |
|---|---|---|---|
| `data/raw/mit_indoor67/` (junction to `D:\<folder>\mit_indoor67`) | MIT Indoor 67 (rooms; place head + "no stairs"), 2.6 GB. MIT lives on D:, reached through the junction data/raw/mit_indoor67 | Hugging Face mirror: https://huggingface.co/datasets/Voxel51/IndoorSceneRecognition (the old MIT .tar link is dead) | `python scripts/00_mit_full.py` |
| `data/raw/stairs_mendeley/` | Staircase Dataset (505 images: up 271, down 231) | https://data.mendeley.com/datasets/7m97gp4yz9/2 | done, included |
| `data/raw/stairs_roboflow/katti/` | Roboflow "Stairs" by katti, 516 images (up 115, down 75, 322 no direction), CC BY 4.0 | https://universe.roboflow.com/katti/stairs-5yily | done, included |
| `data/raw/stairs_roboflow/staircaseclassify/` | Roboflow "up-down" (upstair / downstair), CC BY 4.0 | https://universe.roboflow.com/staircaseclassify/up-down | optional, steps below |

## The MIT junction
MIT lives on D:, reached through the junction data/raw/mit_indoor67. Create it once (PowerShell, in
the project folder):

    New-Item -ItemType Junction -Path data\raw\mit_indoor67 -Target D:\<folder>\mit_indoor67

To remove ONLY the link (files on D: stay): `cmd /c rmdir data\raw\mit_indoor67`.
Never delete it recursively (`Remove-Item -Recurse`, `rm -rf`, `shutil.rmtree`): that can delete the
real files on D:. On a laptop without a D: drive, just download into `data/raw/mit_indoor67/` normally.

## Roboflow download, click by click
1. Sign in (free account).
2. Open the dataset page -> tab **Dataset** -> **Download Dataset**.
3. In the window choose **"Download dataset - Get a code snippet or ZIP file"** -> Continue.
   (Ignore "Train a model" and the credits; we train on our own laptop.)
4. Format: **Pascal VOC XML** (YOLOv11 also works) -> **Download zip to computer**.
5. Extract the zip into the folder from the table.

Fallback for MIT Indoor 67 if Hugging Face fails: the original `indoorCVPR_09.tar` (2.59 GB) on
Academic Torrents: https://academictorrents.com/details/59aa0ad684e5d849f68bad9a6d43a9000a927164
(needs a torrent client; extract into the `mit_dir` folder from `config/data.yaml`).
