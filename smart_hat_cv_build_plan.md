# Plan: Smart Hat Computer Vision (Python)

Each step = one prompt in `prompts/`. In Claude Code type: `Read CLAUDE.md, then do prompts/0X_....md`.
Do not start a step until the previous one's output looks right. Commit with git after each step.

| Step | Prompt | Needs from us | Output to check | Time (estimate) |
|---|---|---|---|---|
| 0 | 00_check_datasets | nothing | results/dataset_check.md (MIT reachable, stairs counts) | 15 min |
| 1 | 01_setup_and_benchmark | nothing (laptop camera is fine) | results/benchmark.md | 1 to 2 h |
| 2 | 02_datasets | nothing (stairs sets included); 10 min of someone labelling 322 stair photos up/down | results/dataset_report.md + 2 sample grids | half a day |
| 3 | 03_train_heads | nothing (QU photos optional at first) | results/accuracy.md + confusion matrices | half a day |
| - | QU photos | the new webcam, mounted on the hat; 1 to 2 sessions on campus | data/qu_photos/ filled, config/qu_split.yaml filled | 2 to 4 h |
| 3b | 03_train_heads again | QU photos | QU test accuracy | 1 h |
| 4 | 04_from_scratch | nothing | results/from_scratch.md | 1 to 2 days |
| 5 | 05_live_app | the webcam | live GUI with voice, demo video | 2 to 3 days |
| 6 | 06_fusion_and_pi (optional) | UNO running the serial sketch; Raspberry Pi 5 | distances in messages; Pi FPS | 1 to 2 days |
| 7 | report + rehearsal | | report numbers, failure cases, provenance table | 2 to 3 days |

**Total: about 2 weeks of part-time work** to a working, evaluated model in a live app; 3 weeks with
the from-scratch module, the report and rehearsal. The demo is in weeks 14 to 15, so start now.

## Who does what (suggestion for 5 students)
- A: setup, YOLO, live app pipeline (steps 1, 5)
- B: datasets and cleaning, provenance table (step 2)
- C: training and evaluation of both heads (step 3)
- D: from-scratch lecture functions and the Hough stair baseline (step 4)
- E: QU photo collection, GUI and voice, report (QU photos, step 5 GUI, step 7)
Everyone must understand and be able to change one part live for the oral exam.

## Definition of done
- Live app on the laptop: video + labels + voice, at least 5 FPS overall.
- Stairs and place heads: accuracy on the public test AND on the QU test, with confusion matrices.
- From-scratch Hough stair detector compared with the trained stairs head on the same test photos.
- Provenance table complete; no faces in our photos.
