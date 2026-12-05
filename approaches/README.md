# The approaches we tried

Each file starts the same app (`app.py`) with another stairs and rooms model. Open a file in VS Code, press **Run**, close
the window to stop. `app1.py` ... `app6.py` use the hat camera; the same names in `video/` play the demo video instead.
`bat/` has the same starts for a double-click (`bat/on_video/` = demo video).
Recordings on the demo video (`recordings/`, not in git): `app1_classic.mp4`, `app2_resnet_svm.mp4`, `app3_finetuned.mp4`, `app4_version_c.mp4`, `app5_dinov2_svm.mp4`, `all_five_side_by_side.mp4`.

| run file | approach | main file to open | trained by | QU test (results/FINAL_RESULTS.md; app6: results/dinov2_finetune_comparison.md) |
|---|---|---|---|---|
| `app1.py` | classic stair detector (lecture code, no learning) | `src/scratch/stair_lines.py` | nothing trained (settings chosen on the validation photos) | stairs / no stairs 52.9 %; going down found 10 of 23 (as "stairs"); no rooms |
| `app2.py` | ResNet-18 + SVM | `src/models/features.py` | `scripts/2_training/15_train_svm.py` | stairs 86.6 %, going down 35 %; rooms 70.7 % |
| `app3.py` | fine-tuned ResNet-18 | `src/models/train.py` | `scripts/2_training/16_finetune.py` | stairs 85.7 %, going down 26 %; rooms 69.5 % |
| `app4.py` | Version C (hand-made features + SVM, no deep learning) | `src/models/version_c.py` | `scripts/2_training/21_version_c.py` | stairs 79.8 %, going down 48 %; rooms 68.3 % |
| `app5.py` | **DINOv2 + SVM (the hat's model)** | `src/models/backbone.py` | `scripts/2_training/15_train_svm.py` (only the SVMs; DINOv2 is ready-made) | **stairs 97.5 %, going down 91 %; rooms 91.5 %** |
| `app6.py` | DINOv2 fine-tuned + softmax layer (comparison only; explained in `results/app6_explained.md`) | `scripts/2_training/32_dinov2_finetune.py` | `scripts/2_training/32_dinov2_finetune.py` (DINOv2's last 2 blocks + our new layer) | stairs 97.5 %, going down 87 %; rooms 95.1 % |

QU test = our own hat-camera photos from places the models never saw (119 stairs photos, 23 of them going down; 82 room
photos). "stairs" for app2 to app6 = up / down / none all right.
