# Datasets and provenance

Keep this table updated. The course grades data provenance and privacy.
Counts and every dropped photo with its reason: results/dataset_report.md.

| Dataset | Used for | URL | Licence | Date downloaded | Images used (after cleaning) |
|---|---|---|---|---|---|
| MIT Indoor 67 (Quattoni and Torralba, CVPR 2009), via Hugging Face mirror Voxel51/IndoorSceneRecognition | place head; stairs `none` | https://web.mit.edu/torralba/www/indoor.html , https://huggingface.co/datasets/Voxel51/IndoorSceneRecognition | research use (mirror card: MIT) | 2026-11-03 (full, 15 620 images, all open; kept on D:, see `mit_dir` in config/data.yaml) | 1 366: place 1 018 (corridor 250, elevator 100, classroom 113, office 108, bathroom 197, other 250 from 8 classes); stairs `none` 348 (from corridor, office, classroom, elevator, bathroom; same photos as the place head may use) |
| Staircase Dataset (Mendeley) | stairs `up` / `down` | https://data.mendeley.com/datasets/7m97gp4yz9/2 | see page | included in the project zip (before 2026-11-03) | 429 of 505: up 268, down 161 (72 flipped or recoloured copies, 3 without label file and 1 label conflict removed) |
| Roboflow "Stairs" (katti), 516 images | stairs `up` / `down` | https://universe.roboflow.com/katti/stairs-5yily | CC BY 4.0 | included in the project zip (before 2026-11-03) | 87 of 516: up 80, down 7 (102 copies of Mendeley or of each other and 1 label conflict removed; 322 without direction not labelled yet; 4 with both) |
| Roboflow "up-down" (StaircaseClassify) | stairs `up` / `down` | https://universe.roboflow.com/staircaseclassify/up-down | CC BY 4.0 | not downloaded (optional) | 0 |
| QU photos (ours) | few in training, most in the QU test set | taken with the hat webcam | ours | not taken yet | 0 |

Ready models (not trained by us):

| Model | Used for | Source | Licence |
|---|---|---|---|
| YOLO11n (COCO) | obstacles | Ultralytics | AGPL-3.0 |
| ResNet-18 (ImageNet) | features for both heads | torchvision | BSD-3-Clause (torchvision) |

Privacy: no recognisable faces in our photos; bathrooms only when empty and with permission;
photos stay on the team's laptops.
