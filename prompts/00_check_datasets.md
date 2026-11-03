# Step 0: check the datasets before anything else

Goal: prove every dataset we need is reachable. Follow CLAUDE.md.

1. Create the venv `.venv` (step 1 will reuse it) and install only: `huggingface_hub pillow`.
2. Run `python scripts/00_check_datasets.py` (already written, do not rewrite it).
   - It checks the two stairs datasets already in `data/raw/` and downloads ONLY the MIT Indoor 67
     label file (about 22 MB) plus 3 images from Hugging Face.
   - Expected for stairs: Mendeley about 505 images (up 271, down 231); Roboflow katti 516 images
     (up 115, down 75, 322 "generic" with no direction, 4 with both).
3. If MIT fails: show me the exact error. If the room names differ (for example a different
   spelling), tell me the real names; do not guess.
4. Show me `results/dataset_check.md`.
