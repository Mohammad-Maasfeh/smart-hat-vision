# The six approaches

The hat itself: open `app.py` (in the main folder) and press Run. Each file here starts the same app (`app.py`)
with another stairs and rooms model; everything else (YOLO, the light check,
the decision rules, the window) is the same. Close the window to stop.

| file | approach | main file | how to run |
|---|---|---|---|
| `app1.py` | classic stair detector (lecture code, no learning, no rooms) | `src/scratch/stair_lines.py` | open `app1.py`, press Run; set `USE_VIDEO = True` for the demo video |
| `app2.py` | ResNet-18 + SVM | `src/models/features.py` | open `app2.py`, press Run; set `USE_VIDEO = True` for the demo video |
| `app3.py` | fine-tuned ResNet-18 | `src/models/train.py` | open `app3.py`, press Run; set `USE_VIDEO = True` for the demo video |
| `app4.py` | Version C (hand-made features + SVM, no deep learning) | `src/models/version_c.py` | open `app4.py`, press Run; set `USE_VIDEO = True` for the demo video |
| `app5.py` | **DINOv2 + SVM (the hat's model)** | `src/models/backbone.py` | open `app5.py`, press Run; set `USE_VIDEO = True` for the demo video |
| `app6.py` | DINOv2 fine-tuned + softmax layer (comparison only; `results/app6_explained.md`) | `scripts/2_training/32_dinov2_finetune.py` | open `app6.py`, press Run; set `USE_VIDEO = True` for the demo video |

`USE_VIDEO = False` (the default) = the hat camera (`camera_index` in `config/app.yaml`). If the hat camera is not
plugged in, the file stops before any camera is opened, so the laptop's own camera is never used.

Recordings on the demo video (`recordings/`, not in git): `app1_classic.mp4`, `app2_resnet_svm.mp4`,
`app3_finetuned.mp4`, `app4_version_c.mp4`, `app5_dinov2_svm.mp4`, `app6_dinov2_finetuned.mp4`,
`all_six_side_by_side.mp4`. In app1's video the green lines are the stair lines it counted as steps, the red lines
the other nearly horizontal lines it found but did not count.

Results on our QU test photos: `results/FINAL_RESULTS.md` (app1 to app5) and `results/dinov2_finetune_comparison.md`
(app6).
