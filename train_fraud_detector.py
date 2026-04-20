#!/usr/bin/env python3
"""
IEEE-CIS Credit Card Fraud Detection with FT-Transformer
Training script with model saving and evaluation
"""

import warnings
warnings.filterwarnings('ignore')

import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.optim import AdamW
from torch.cuda.amp import autocast, GradScaler
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import json
import os
from pathlib import Path

# Set random seeds so repeated runs are easier to compare.
# This does not make every GPU operation perfectly identical, but it helps a lot.
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# Favor deterministic kernels over speed-oriented kernel selection.
# Useful while iterating on model quality so metric changes are meaningful.
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# Device selection
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
print(f"PyTorch version: {torch.__version__}\n")

# ============================================================================
# 1. LOAD DATA
# ============================================================================
print("=" * 70)
print("STEP 1: Loading Data")
print("=" * 70)

print("Loading transaction data...")
train_transaction = pd.read_csv("train_transaction.csv")
train_identity = pd.read_csv("train_identity.csv")

print(f"Transaction shape: {train_transaction.shape}")
print(f"Identity shape: {train_identity.shape}")

# Keep all transaction rows and join identity columns when present.
# Some transactions do not have identity records, so we keep a left join.
print("\nMerging transaction and identity data...")
train_data = train_transaction.merge(train_identity, on="TransactionID", how="left")
print(f"Merged data shape: {train_data.shape}")

# Load test data
print("\nLoading test data...")
test_transaction = pd.read_csv("test_transaction.csv")
test_identity = pd.read_csv("test_identity.csv")
test_data = test_transaction.merge(test_identity, on="TransactionID", how="left")
print(f"Test data shape: {test_data.shape}")

# Inspect target variable
print(f"\nTarget variable distribution (Train):")
print(train_data['isFraud'].value_counts())
print(f"Fraud rate: {train_data['isFraud'].mean():.4f}")

# ============================================================================
# 2. FEATURE ENGINEERING
# ============================================================================
print("\n" + "=" * 70)
print("STEP 2: Feature Engineering and Memory Optimization")
print("=" * 70)

# Start with a broad schema from pandas dtypes and trim it down afterward.
categorical_features = [col for col in train_data.columns if train_data[col].dtype == 'object']
numerical_features = [col for col in train_data.columns if train_data[col].dtype in ['int64', 'float64']]

# The label and row identifier are not model inputs.
if 'isFraud' in numerical_features:
    numerical_features.remove('isFraud')
if 'TransactionID' in numerical_features:
    numerical_features.remove('TransactionID')
if 'TransactionID' in categorical_features:
    categorical_features.remove('TransactionID')

print(f"Categorical features ({len(categorical_features)}): {categorical_features[:5]}...")
print(f"Numerical features ({len(numerical_features)}): {numerical_features[:5]}...")

# Drop columns that are likely to add noise or sparse memorization.
# The threshold is intentionally simple and conservative for a baseline run.
missing_threshold = 0.5
cols_to_drop = [col for col in train_data.columns if train_data[col].isnull().mean() > missing_threshold]

# High-cardinality categoricals can explode embedding tables and overfit fast.
# For this training script, cap them early to keep memory/training stable.
for col in categorical_features:
    if col not in cols_to_drop and train_data[col].nunique() > 100:
        cols_to_drop.append(col)

print(f"\nDropping {len(cols_to_drop)} columns with >50% missing or >100 unique values")

# Drop columns
train_data = train_data.drop(columns=cols_to_drop, errors='ignore')
test_data = test_data.drop(columns=cols_to_drop, errors='ignore')

# Update feature lists
categorical_features = [f for f in categorical_features if f not in cols_to_drop]
numerical_features = [f for f in numerical_features if f not in cols_to_drop]

print(f"Final categorical features: {len(categorical_features)}")
print(f"Final numerical features: {len(numerical_features)}")

# Downcast numeric columns to shrink RAM usage without changing values semantically.
def optimize_memory(df):
    for col in df.columns:
        if df[col].dtype == 'int64':
            df[col] = pd.to_numeric(df[col], downcast='integer')
        elif df[col].dtype == 'float64':
            df[col] = pd.to_numeric(df[col], downcast='float')
    return df

train_data = optimize_memory(train_data)
test_data = optimize_memory(test_data)

print(f"\nMemory usage after optimization:")
print(f"Train: {train_data.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
print(f"Test: {test_data.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

# ============================================================================
# 3. PREPROCESSING PIPELINE
# ============================================================================
print("\n" + "=" * 70)
print("STEP 3: Building Preprocessing Pipeline")
print("=" * 70)

class PreprocessingPipeline:
    def __init__(self, numerical_features, categorical_features):
        self.numerical_features = numerical_features
        self.categorical_features = categorical_features
        self.scaler = StandardScaler()
        self.encoders = {}
        self.feature_to_index = {}
        
    def fit(self, X):
        """Fit preprocessing on training data only"""
        # Median imputation keeps the pipeline fast and robust to extreme values.
        X_num = X[self.numerical_features].copy()
        X_num = X_num.fillna(X_num.median())
        self.scaler.fit(X_num)
        
        for cat_col in self.categorical_features:
            # Treat missing as an explicit category to preserve information.
            X_cat = X[cat_col].fillna("missing").astype(str)
            encoder = LabelEncoder()
            encoder.fit(X_cat)
            self.encoders[cat_col] = encoder
        
        # Save a stable feature ordering so training and inference stay aligned.
        idx = 0
        for num_col in self.numerical_features:
            self.feature_to_index[num_col] = idx
            idx += 1
        for cat_col in self.categorical_features:
            self.feature_to_index[cat_col] = idx
            idx += 1
            
        return self
    
    def transform(self, X):
        """Transform data using fitted preprocessors"""
        X = X.copy()
        
        # Apply the same numeric cleaning/scaling learned from the training split.
        X_num = X[self.numerical_features].copy()
        X_num = X_num.fillna(X_num.median())
        X_num_scaled = self.scaler.transform(X_num)
        
        X_cat_encoded = {}
        for cat_col in self.categorical_features:
            # Convert to string first so mixed-type columns are handled consistently.
            X_cat = X[cat_col].fillna("missing").astype(str)
            encoded = self.encoders[cat_col].transform(X_cat)
            X_cat_encoded[cat_col] = encoded
        
        return X_num_scaled, X_cat_encoded
    
    def fit_transform(self, X):
        return self.fit(X).transform(X)

# Use chronological splitting, not random splitting.
# Fraud patterns drift over time; this makes validation closer to real deployment.
train_data_sorted = train_data.sort_values('TransactionDT').reset_index(drop=True)

train_size = int(0.70 * len(train_data_sorted))
val_size = int(0.15 * len(train_data_sorted))

train_idx = train_data_sorted.iloc[:train_size]
val_idx = train_data_sorted.iloc[train_size:train_size + val_size]
test_idx = train_data_sorted.iloc[train_size + val_size:]

print(f"Train size: {len(train_idx)} samples")
print(f"Validation size: {len(val_idx)} samples")
print(f"Test size: {len(test_idx)} samples")

y_train = train_idx['isFraud'].values
y_val = val_idx['isFraud'].values
y_test = test_idx['isFraud'].values

print(f"\nFraud rate - Train: {y_train.mean():.4f}, Val: {y_val.mean():.4f}, Test: {y_test.mean():.4f}")

# Fit only on train to avoid leaking statistics from future periods.
pipeline = PreprocessingPipeline(numerical_features, categorical_features)
X_train_num, X_train_cat = pipeline.fit_transform(train_idx)
X_val_num, X_val_cat = pipeline.transform(val_idx)
X_test_num, X_test_cat = pipeline.transform(test_idx)

print(f"\nTransformed data shapes:")
print(f"Train numeric: {X_train_num.shape}")
print(f"Test numeric: {X_test_num.shape}")

# ============================================================================
# 4. CLASS IMBALANCE STRATEGY
# ============================================================================
print("\n" + "=" * 70)
print("STEP 4: Class Imbalance Strategy")
print("=" * 70)

class_counts = np.bincount(y_train)
class_weights = 1.0 / class_counts
class_weights = class_weights / class_weights.sum() * len(class_weights)

print(f"Class distribution - Non-fraud: {class_counts[0]}, Fraud: {class_counts[1]}")
print(f"Class weights: {class_weights}")

# Increase positive-class penalty in the BCE loss, then also rebalance batches.
# Using both often helps in highly imbalanced fraud data.
pos_weight = torch.tensor([class_weights[1] / class_weights[0]], device=device, dtype=torch.float32)
print(f"Position weight (for BCEWithLogitsLoss): {pos_weight.item():.4f}")

sample_weights = torch.tensor([class_weights[label] for label in y_train], dtype=torch.float32)
sampler = WeightedRandomSampler(sample_weights, num_samples=len(y_train), replacement=True)

# ============================================================================
# 5. MODEL DEFINITION
# ============================================================================
print("\n" + "=" * 70)
print("STEP 5: Defining FT-Transformer Model")
print("=" * 70)

class FraudDataset(Dataset):
    def __init__(self, X_num, X_cat, y):
        self.X_num = torch.tensor(X_num, dtype=torch.float32)
        self.X_cat = {k: torch.tensor(v, dtype=torch.long) for k, v in X_cat.items()}
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
        self.cat_features = list(X_cat.keys())
        
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        # Return a dict so the training step can address numeric/categorical tensors by name.
        return {
            'X_num': self.X_num[idx],
            'X_cat': {k: self.X_cat[k][idx] for k in self.cat_features},
            'y': self.y[idx]
        }

class FTTransformer(nn.Module):
    def __init__(self, num_numerical_features, num_categorical_features, 
                 categorical_cardinalities, embed_dim=128, num_heads=8, 
                 num_layers=6, mlp_dim=512, dropout=0.2):
        super(FTTransformer, self).__init__()
        
        self.num_numerical_features = num_numerical_features
        self.num_categorical_features = num_categorical_features
        self.embed_dim = embed_dim
        
        # Project all numeric features into one dense token.
        self.num_projection = nn.Linear(num_numerical_features, embed_dim)
        
        # One embedding table per categorical field (with a small safety margin in vocab size).
        self.cat_embeddings = nn.ModuleDict({
            f"embed_{i}": nn.Embedding(card + 2, embed_dim)
            for i, (name, card) in enumerate(categorical_cardinalities.items())
        })
        
        # Learnable [CLS]-style token used to summarize the row for classification.
        self.class_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        
        # Positional embeddings let the transformer distinguish token roles.
        total_features = 1 + num_categorical_features + 1
        self.pos_encoding = nn.Parameter(torch.randn(1, total_features, embed_dim))
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=mlp_dim,
            dropout=dropout, batch_first=True, activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, 1)
        )
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, X_num, X_cat):
        batch_size = X_num.shape[0]
        
        # Numeric branch becomes a single token.
        num_tokens = self.num_projection(X_num)
        num_tokens = num_tokens.unsqueeze(1)
        
        # Categorical branch becomes one token per categorical feature.
        cat_tokens = []
        for i, (name, tensor) in enumerate(X_cat.items()):
            embed = self.cat_embeddings[f"embed_{i}"](tensor)
            cat_tokens.append(embed.unsqueeze(1))
        
        cat_tokens = torch.cat(cat_tokens, dim=1) if cat_tokens else torch.tensor([])
        
        class_token = self.class_token.expand(batch_size, -1, -1)
        
        # Final sequence layout: [CLS] + [NUM] + [CAT_1 ... CAT_n]
        if cat_tokens.numel() > 0:
            x = torch.cat([class_token, num_tokens, cat_tokens], dim=1)
        else:
            x = torch.cat([class_token, num_tokens], dim=1)
        
        x = x + self.pos_encoding[:, :x.shape[1], :]
        x = self.dropout(x)
        
        # Transformer mixes interactions across all feature tokens.
        x = self.transformer(x)
        
        # Read out the class token only; this is the row representation.
        class_output = x[:, 0, :]
        
        logits = self.mlp_head(class_output)
        
        return logits

# Initialize model
cat_cardinalities = {}
for i, cat_col in enumerate(categorical_features):
    cat_cardinalities[cat_col] = int(train_idx[cat_col].nunique())

model = FTTransformer(
    num_numerical_features=len(numerical_features),
    num_categorical_features=len(categorical_features),
    categorical_cardinalities=cat_cardinalities,
    embed_dim=64,
    num_heads=4,
    num_layers=4,
    mlp_dim=256,
    dropout=0.2
).to(device)

print(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters")

# ============================================================================
# 6. TRAINING
# ============================================================================
print("\n" + "=" * 70)
print("STEP 6: Training Model")
print("=" * 70)

train_dataset = FraudDataset(X_train_num, X_train_cat, y_train)
val_dataset = FraudDataset(X_val_num, X_val_cat, y_val)

train_loader = DataLoader(train_dataset, batch_size=256, sampler=sampler, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=512, shuffle=False, num_workers=0)

optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20, eta_min=1e-5)

# BCEWithLogitsLoss combines sigmoid + BCE in a numerically stable form.
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
scaler = GradScaler()

num_epochs = 20
early_stopping_patience = 5
best_val_auc = 0
patience_counter = 0
best_model_path = "best_fraud_detector.pt"

history = {'train_loss': [], 'val_loss': [], 'val_auc': []}

print(f"Training for {num_epochs} epochs...\n")

for epoch in range(num_epochs):
    # Training
    model.train()
    train_loss = 0
    train_batch_count = 0
    
    for batch in train_loader:
        X_num = batch['X_num'].to(device)
        X_cat = {k: v.to(device) for k, v in batch['X_cat'].items()}
        y = batch['y'].to(device)
        
        # Clear stale gradients before each optimization step.
        optimizer.zero_grad()
        
        # Mixed precision speeds up compatible GPUs and usually reduces memory use.
        with autocast():
            logits = model(X_num, X_cat)
            loss = criterion(logits, y)
        
        scaler.scale(loss).backward()
        # Clip gradients to keep occasional unstable batches from exploding.
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        
        train_loss += loss.item()
        train_batch_count += 1
    
    scheduler.step()
    avg_train_loss = train_loss / train_batch_count
    history['train_loss'].append(avg_train_loss)
    
    # Validation
    model.eval()
    val_loss = 0
    val_preds = []
    val_batch_count = 0
    
    with torch.no_grad():
        for batch in val_loader:
            X_num = batch['X_num'].to(device)
            X_cat = {k: v.to(device) for k, v in batch['X_cat'].items()}
            y = batch['y'].to(device)
            
            logits = model(X_num, X_cat)
            loss = criterion(logits, y)
            
            val_loss += loss.item()
            val_preds.append(torch.sigmoid(logits).cpu().numpy())
            val_batch_count += 1
    
    avg_val_loss = val_loss / val_batch_count
    val_preds = np.concatenate(val_preds).ravel()
    val_auc = roc_auc_score(y_val, val_preds)
    
    history['val_loss'].append(avg_val_loss)
    history['val_auc'].append(val_auc)
    
    # Track validation AUC and keep the best checkpoint.
    # AUC is threshold-independent, so it is a strong signal during training.
    if val_auc > best_val_auc:
        best_val_auc = val_auc
        patience_counter = 0
        torch.save(model.state_dict(), best_model_path)
        print(f"Epoch {epoch+1:2d} - Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, Val AUC: {val_auc:.4f} ✓")
    else:
        patience_counter += 1
        print(f"Epoch {epoch+1:2d} - Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, Val AUC: {val_auc:.4f}")
        
        if patience_counter >= early_stopping_patience:
            print(f"\nEarly stopping triggered after {epoch+1} epochs")
            break

model.load_state_dict(torch.load(best_model_path, map_location=device))
print(f"\nLoaded best model (Val AUC: {best_val_auc:.4f})")

# ============================================================================
# 7. EVALUATION
# ============================================================================
print("\n" + "=" * 70)
print("STEP 7: Model Evaluation")
print("=" * 70)

def evaluate_model(model, data_loader, threshold=0.5):
    model.eval()
    all_preds = []
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        for batch in data_loader:
            X_num = batch['X_num'].to(device)
            X_cat = {k: v.to(device) for k, v in batch['X_cat'].items()}
            y = batch['y'].to(device)
            
            logits = model(X_num, X_cat)
            probs = torch.sigmoid(logits).cpu().numpy().ravel()
            # Threshold turns probabilities into operational yes/no fraud decisions.
            preds = (probs >= threshold).astype(int)
            
            all_preds.extend(preds)
            all_probs.extend(probs)
            all_labels.extend(y.cpu().numpy().ravel())
    
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    
    accuracy = accuracy_score(all_labels, all_preds)
    auc = roc_auc_score(all_labels, all_probs)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    
    return {
        'accuracy': accuracy,
        'auc': auc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'predictions': all_preds,
        'probabilities': all_probs,
        'labels': all_labels
    }

# Tune the decision threshold on validation data instead of assuming 0.50.
# For fraud, business goals often prefer a precision/recall trade-off.
print("Finding optimal decision threshold...")
val_results = evaluate_model(model, val_loader, threshold=0.5)
print(f"\nValidation Performance (default threshold=0.5):")
print(f"  Accuracy:  {val_results['accuracy']:.4f}")
print(f"  AUC-ROC:   {val_results['auc']:.4f}")
print(f"  Precision: {val_results['precision']:.4f}")
print(f"  Recall:    {val_results['recall']:.4f}")
print(f"  F1-Score:  {val_results['f1']:.4f}")

best_f1 = 0
best_threshold = 0.5
thresholds = np.arange(0.1, 0.95, 0.05)

for thresh in thresholds:
    preds = (val_results['probabilities'] >= thresh).astype(int)
    f1 = f1_score(val_results['labels'], preds, zero_division=0)
    if f1 > best_f1:
        best_f1 = f1
        best_threshold = thresh

print(f"\nOptimal threshold: {best_threshold:.2f} (F1: {best_f1:.4f})")

# Evaluate on test set
test_dataset = FraudDataset(X_test_num, X_test_cat, y_test)
test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False, num_workers=0)

test_results = evaluate_model(model, test_loader, threshold=best_threshold)

print("\n" + "=" * 70)
print("FINAL TEST SET RESULTS")
print("=" * 70)
print(f"Decision Threshold: {best_threshold:.2f}")
print(f"\nAccuracy:  {test_results['accuracy']:.4f}")
print(f"AUC-ROC:   {test_results['auc']:.4f}")
print(f"Precision: {test_results['precision']:.4f}")
print(f"Recall:    {test_results['recall']:.4f}")
print(f"F1-Score:  {test_results['f1']:.4f}")

cm = confusion_matrix(test_results['labels'], test_results['predictions'])
print("\nConfusion Matrix:")
print(f"  True Negatives:  {cm[0, 0]:6d}")
print(f"  False Positives: {cm[0, 1]:6d}")
print(f"  False Negatives: {cm[1, 0]:6d}")
print(f"  True Positives:  {cm[1, 1]:6d}")

specificity = cm[0, 0] / (cm[0, 0] + cm[0, 1]) if (cm[0, 0] + cm[0, 1]) > 0 else 0
sensitivity = cm[1, 1] / (cm[1, 0] + cm[1, 1]) if (cm[1, 0] + cm[1, 1]) > 0 else 0

print(f"\nSensitivity (Recall): {sensitivity:.4f}")
print(f"Specificity:          {specificity:.4f}")
print("=" * 70)

# ============================================================================
# 8. SAVE ARTIFACTS
# ============================================================================
print("\n" + "=" * 70)
print("STEP 8: Saving Model and Artifacts")
print("=" * 70)

os.makedirs("models", exist_ok=True)

# Save model
model_save_path = "models/fraud_detector_model.pt"
torch.save(model.state_dict(), model_save_path)
print(f"✓ Model saved to {model_save_path}")

# Save preprocessing pipeline
pipeline_save_path = "models/preprocessing_pipeline.pkl"
with open(pipeline_save_path, 'wb') as f:
    pickle.dump(pipeline, f)
print(f"✓ Preprocessing pipeline saved to {pipeline_save_path}")

# Save enough metadata to reproduce inference-time preprocessing and model setup.
metadata = {
    'numerical_features': numerical_features,
    'categorical_features': categorical_features,
    'decision_threshold': best_threshold,
    'model_config': {
        'num_numerical_features': len(numerical_features),
        'num_categorical_features': len(categorical_features),
        'embed_dim': 64,
        'num_heads': 4,
        'num_layers': 4,
        'mlp_dim': 256,
        'dropout': 0.2
    },
    'test_metrics': {
        'accuracy': float(test_results['accuracy']),
        'auc_roc': float(test_results['auc']),
        'precision': float(test_results['precision']),
        'recall': float(test_results['recall']),
        'f1_score': float(test_results['f1']),
        'sensitivity': float(sensitivity),
        'specificity': float(specificity)
    }
}

metadata_save_path = "models/inference_metadata.json"
with open(metadata_save_path, 'w') as f:
    json.dump(metadata, f, indent=2)
print(f"✓ Inference metadata saved to {metadata_save_path}")

# Persist encoder class lists for transparent category-to-index mapping at inference.
encoder_mappings = {}
for cat_col, encoder in pipeline.encoders.items():
    encoder_mappings[cat_col] = {
        'classes': list(encoder.classes_),
        'n_classes': len(encoder.classes_)
    }

encoder_save_path = "models/encoder_mappings.pkl"
with open(encoder_save_path, 'wb') as f:
    pickle.dump(encoder_mappings, f)
print(f"✓ Encoder mappings saved to {encoder_save_path}")

print("\n✓ All artifacts saved successfully!")
print("\nSaved files:")
print(f"  - {model_save_path}")
print(f"  - {pipeline_save_path}")
print(f"  - {metadata_save_path}")
print(f"  - {encoder_save_path}")
print(f"  - {best_model_path}")

print("\n" + "=" * 70)
print("TRAINING COMPLETE!")
print("=" * 70)
