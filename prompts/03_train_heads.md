# Step 3: train and evaluate the two heads

Goal: a trained stairs head and place head, evaluated honestly. Follow CLAUDE.md. Use the manifests
from step 2 (train / val / test, public and QU). Run on the GPU.

1. `src/models/features.py`: ResNet-18 (ImageNet) feature extractor, 224x224, ImageNet
   normalisation, 512 features per image. Cache features to `data/processed/features_<head>.npz`.

2. Baseline, `scripts/20_train_svm.py --head stairs|place`:
   - scikit-learn SVM (try linear and RBF, choose C on the **val** split only)
   - save to `models/<head>_svm.joblib`

3. Fine-tuning, `scripts/21_finetune.py --head stairs|place`:
   - ResNet-18, new last layer for our classes, augmentation on train only (random resized crop,
     horizontal flip, small rotation up to 10 degrees, brightness/contrast jitter, slight blur)
   - batch 32, AdamW, about 15 epochs, early stopping on val accuracy, class weights ALWAYS (the
     classes are not balanced: weights from the train split, see "Class weights" in results/dataset_report.md;
     the SVM gets class_weight too)
   - save best weights `models/<head>_resnet18.pt` and an ONNX export `models/<head>_resnet18.onnx`
     (check the ONNX output matches PyTorch on 10 images)
   - plot train/val loss and accuracy to `results/<head>_curves.png`

4. Evaluation, `scripts/23_evaluate.py --head stairs|place` (was 22_evaluate.py), for BOTH models (SVM and fine-tuned):
   - accuracy, per-class precision/recall/F1, confusion matrix image
   - SEPARATELY on: public test, and QU test (if QU photos exist)
   - 12 example mistakes saved as an image grid `results/<head>_mistakes.jpg` for failure analysis
   - inference time per image on GPU and CPU

5. `results/accuracy.md`: one table per head (model x test set), the confusion matrices, which model
   we keep and why, and 3 to 5 sentences on the typical mistakes.

Show me `results/accuracy.md`.
