# Datasets and provenance

Keep this table updated. The course grades data provenance and privacy.

| Dataset | Used for | URL | Licence | Date downloaded | Images used (after cleaning) |
|---|---|---|---|---|---|
| MIT Indoor 67 (Quattoni and Torralba, CVPR 2009), via Hugging Face mirror Voxel51/IndoorSceneRecognition | place head; stairs `none` | https://web.mit.edu/torralba/www/indoor.html , https://huggingface.co/datasets/Voxel51/IndoorSceneRecognition | research use (mirror card: MIT) | 2026-11-03 (full, 15 620 images, all open; kept on D:, see `mit_dir` in config/data.yaml) | |
| Staircase Dataset (Mendeley) | stairs `up` / `down` | https://data.mendeley.com/datasets/7m97gp4yz9/2 | see page | | |
| Roboflow "Stairs" (katti), 516 images | stairs `up` / `down` | https://universe.roboflow.com/katti/stairs-5yily | CC BY 4.0 | | |
| Roboflow "up-down" (StaircaseClassify) | stairs `up` / `down` | https://universe.roboflow.com/staircaseclassify/up-down | CC BY 4.0 | | |
| QU photos (ours) | few in training, most in the QU test set | taken with the hat webcam | ours | | |

Ready models (not trained by us):

| Model | Used for | Source | Licence |
|---|---|---|---|
| YOLO11n (COCO) | obstacles | Ultralytics | AGPL-3.0 |
| ResNet-18 (ImageNet) | features for both heads | torchvision | BSD-3-Clause (torchvision) |

Privacy: no recognisable faces in our photos; bathrooms only when empty and with permission;
photos stay on the team's laptops.
