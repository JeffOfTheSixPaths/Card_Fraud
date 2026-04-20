# IEEE-CIS Credit Card Fraud Detection (PyTorch)

This project trains a fraud detection model on the IEEE-CIS dataset using a PyTorch FT-Transformer style architecture.

## What this project does
- Loads and merges `train_transaction.csv` + `train_identity.csv`
- Performs feature filtering, memory optimization, and preprocessing
- Uses a time-aware train/validation/test split
- Handles class imbalance with weighted sampling and weighted BCE loss
- Trains a deep tabular model and evaluates fraud metrics
- Saves model + preprocessing artifacts for inference

## Dataset files
- `train_transaction.csv`
- `train_identity.csv`
- `test_transaction.csv`
- `test_identity.csv`

## Main training script
- `train_fraud_detector.py`

Run training:

```bash
python3 train_fraud_detector.py
```

## Saved artifacts
After training, artifacts are saved in:
- `models/fraud_detector_model.pt`
- `models/preprocessing_pipeline.pkl`
- `models/inference_metadata.json`
- `models/encoder_mappings.pkl`
- `best_fraud_detector.pt`

## Latest reported test metrics
- Accuracy: 0.5216
- ROC-AUC: 0.8381
- Precision: 0.0617
- Recall: 0.8975
- F1-score: 0.1155

Note: For fraud detection, ROC-AUC, precision, and recall are more informative than accuracy because the data is highly imbalanced.
