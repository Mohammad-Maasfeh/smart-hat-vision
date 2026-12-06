# Downloads

On our laptop `stairs_mendeley/` and `stairs_roboflow/katti/` are already here, extracted; on a new copy, download
them from the links below. `scripts/1_data/01_mit_full.py` downloads MIT Indoor 67. The second Roboflow set is optional. Keep each dataset in its own folder, extracted, as received.

| Folder | Dataset | Link | Who |
|---|---|---|---|
| `data/raw/mit_indoor67/` (on our laptop a junction to a folder on D:) | MIT Indoor 67 (rooms; place head + "no stairs"), 2.6 GB. MIT lives on D:, reached through the junction data/raw/mit_indoor67 | Hugging Face mirror: https://huggingface.co/datasets/Voxel51/IndoorSceneRecognition (the old MIT .tar link is dead) | `python scripts/1_data/01_mit_full.py` |
| `data/raw/stairs_mendeley/` | Staircase Dataset (505 images: up 271, down 231, 3 without label file; those 3 were deleted on 2026-11-03, see results/removed_files.md, so 502 are left) | https://data.mendeley.com/datasets/7m97gp4yz9/2 | done, included |
| `data/raw/stairs_roboflow/katti/` | Roboflow "Stairs" by katti, 516 images (up 115, down 75, 322 no direction), CC BY 4.0 | https://universe.roboflow.com/katti/stairs-5yily | done, included |
| `data/raw/stairs_roboflow/staircaseclassify/` | Roboflow "up-down" v1 (folder format: upstair / downstair), 1 523 images, CC BY 4.0 | https://universe.roboflow.com/staircaseclassify/up-down | done 2026-11-03 (folder format, steps below) |
| `data/raw/places365/` (on our laptop a junction to a folder on D:) | Places365 validation set, small 256 px (36 500 photos, 100 per category), 1.1 GB on D: (the two downloaded tar files are kept) | http://places2.csail.mit.edu/ | `python scripts/1_data/02_places365.py` |

## The MIT and Places365 junctions
MIT lives on D:, reached through the junction data/raw/mit_indoor67; Places365 the same way through
data/raw/places365, and the Hugging Face cache (hf_home) through data/raw/hf_cache. Create them once (PowerShell,
in the project folder; <folder> = a folder on the big drive):

    New-Item -ItemType Junction -Path data\raw\mit_indoor67 -Target D:\<folder>\mit_indoor67
    New-Item -ItemType Junction -Path data\raw\places365 -Target D:\<folder>\places365
    New-Item -ItemType Junction -Path data\raw\hf_cache -Target D:\<folder>\hf_cache

To remove ONLY a link (files on D: stay): `cmd /c rmdir data\raw\mit_indoor67` (or `data\raw\places365`).
Never delete them recursively (`Remove-Item -Recurse`, `rm -rf`, `shutil.rmtree`): that can delete the
real files on D:. On a laptop without a D: drive, just download into the folder normally.

## Roboflow download, click by click
1. Sign in (free account).
2. Open the dataset page -> tab **Dataset** -> **Download Dataset**.
3. In the window choose **"Download dataset - Get a code snippet or ZIP file"** -> Continue.
   (Ignore "Train a model" and the credits; we train on our own laptop.)
4. Format: **Pascal VOC XML** (YOLOv11 also works; for a classification set like staircaseclassify
   the **Folder Structure** format) -> **Download zip to computer**.
5. Extract the zip into the folder from the table.

Fallback for MIT Indoor 67 if Hugging Face fails: the original `indoorCVPR_09.tar` (2.59 GB) on
Academic Torrents: https://academictorrents.com/details/59aa0ad684e5d849f68bad9a6d43a9000a927164
(needs a torrent client; extract into the `mit_dir` folder from `config/data.yaml`).
