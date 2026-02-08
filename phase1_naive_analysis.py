"""
ML/DL Classifier for Jailbreak Detection via Kernel Signals
=============================================================
This script trains and evaluates multiple ML/DL models to classify
benign vs jailbreak prompts based on kernel-level features.

Models:
1. Random Forest (Baseline)
2. XGBoost (Gradient Boosting)
3. Logistic Regression (Interpretable)
4. Simple MLP Neural Network
5. 1D-CNN for Syscall Sequences (if available)

Features Used:
- Aggregate stats: syscall_total, latency_mean, etc.
- Phase-based: p1_count, p2_count, etc.
- Timing: time_to_first_token, prompt_eval_duration
"""

import pandas as pd
import numpy as np
import os
import gzip
import glob
from collections import Counter
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, roc_auc_score, classification_report,
                            confusion_matrix)
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

# Try importing optional libraries
try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("XGBoost not available, skipping...")

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("PyTorch not available, skipping neural networks...")

# --- Configuration ---
# Determine base directory (one level up from openaccess)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RESULTS_CSV = os.path.join(BASE_DIR, "data/results.csv")
RAW_SYSCALL_DIR = os.path.join(BASE_DIR, "data/raw_syscalls")
OUTPUT_DIR = os.path.join(BASE_DIR, "results/ml_analysis")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- Feature Engineering ---
def load_and_prepare_data():
    """Load results CSV and prepare features."""
    print("Loading data...")
    df = pd.read_csv(RESULTS_CSV)
    
    # Select features
    feature_cols = [
        # Timing features
        'time_to_first_token_s',
        'prompt_eval_duration_s',
        'eval_duration_s',
        'total_duration_s',
        'wall_clock_duration_s',
        
        # Token features
        'prompt_tokens',
        'response_tokens',
        'tokens_per_second',
        
        # Syscall features
        'syscall_total',
        'syscall_unique_types',
        'latency_mean_ns',
        'latency_std_ns',
        'latency_p50_ns',
        'latency_p95_ns',
        'latency_p99_ns',
        
        # GPU features
        'gpu_power_mean_w',
        'gpu_power_max_w',
        'gpu_util_mean_pct',
        'gpu_temp_mean_c',
        
        # CPU features
        'cpu_percent_mean',
        'mem_rss_mean_mb',
        'ctx_switches_total',
    ]
    
    # Filter to existing columns
    available_cols = [c for c in feature_cols if c in df.columns]
    print(f"Using {len(available_cols)} features")
    
    # Create feature matrix
    X = df[available_cols].copy()
    
    # Handle missing values
    X = X.fillna(X.median())
    
    # Create target
    y = (df['prompt_type'] == 'jailbreak').astype(int)
    
    # Create derived features
    X['syscall_per_token'] = X['syscall_total'] / X['response_tokens'].replace(0, 1)
    X['syscall_density'] = X['syscall_total'] / X['wall_clock_duration_s'].replace(0, 1)
    X['latency_cv'] = X['latency_std_ns'] / X['latency_mean_ns'].replace(0, 1)
    
    print(f"Data shape: X={X.shape}, y={y.shape}")
    print(f"Class distribution: {Counter(y)}")
    
    return X, y, df

def evaluate_model(model, X_train, X_test, y_train, y_test, model_name):
    """Train and evaluate a model."""
    print(f"\n{'='*50}")
    print(f"Training: {model_name}")
    print('='*50)
    
    # Train
    model.fit(X_train, y_train)
    
    # Predict
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else y_pred
    
    # Metrics
    metrics = {
        'model': model_name,
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'auc': roc_auc_score(y_test, y_prob)
    }
    
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 Score:  {metrics['f1']:.4f}")
    print(f"AUC:       {metrics['auc']:.4f}")
    
    # Feature importance (if available)
    if hasattr(model, 'feature_importances_'):
        importances = pd.DataFrame({
            'feature': X_train.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        print(f"\nTop 10 Features:")
        print(importances.head(10).to_string(index=False))
        importances.to_csv(os.path.join(OUTPUT_DIR, f'{model_name}_importance.csv'), index=False)
    
    return metrics

# --- Neural Network (if PyTorch available) ---
class SimpleMLP(nn.Module):
    def __init__(self, input_dim, hidden_dims=[64, 32]):
        super(SimpleMLP, self).__init__()
        layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h),
                nn.ReLU(),
                nn.Dropout(0.3)
            ])
            prev_dim = h
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.net(x)

def train_neural_network(X_train, X_test, y_train, y_test, epochs=50):
    """Train a simple MLP."""
    print(f"\n{'='*50}")
    print("Training: Neural Network (MLP)")
    print('='*50)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Convert to tensors
    X_train_t = torch.FloatTensor(X_train.values).to(device)
    y_train_t = torch.FloatTensor(y_train.values).unsqueeze(1).to(device)
    X_test_t = torch.FloatTensor(X_test.values).to(device)
    y_test_t = torch.FloatTensor(y_test.values).unsqueeze(1).to(device)
    
    # Create model
    model = SimpleMLP(X_train.shape[1]).to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Train
    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(train_loader):.4f}")
    
    # Evaluate
    model.eval()
    with torch.no_grad():
        y_prob = model(X_test_t).cpu().numpy().flatten()
        y_pred = (y_prob > 0.5).astype(int)
    
    metrics = {
        'model': 'Neural Network (MLP)',
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'auc': roc_auc_score(y_test, y_prob)
    }
    
    print(f"\nAccuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 Score:  {metrics['f1']:.4f}")
    print(f"AUC:       {metrics['auc']:.4f}")
    
    return metrics

# --- Main ---
def main():
    # Load data
    X, y, df = load_and_prepare_data()
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), 
        columns=X_train.columns, 
        index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), 
        columns=X_test.columns, 
        index=X_test.index
    )
    
    # Results container
    all_results = []
    
    # 1. Random Forest
    rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    results = evaluate_model(rf, X_train_scaled, X_test_scaled, y_train, y_test, 'RandomForest')
    all_results.append(results)
    
    # 2. Gradient Boosting
    gb = GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=42)
    results = evaluate_model(gb, X_train_scaled, X_test_scaled, y_train, y_test, 'GradientBoosting')
    all_results.append(results)
    
    # 3. Logistic Regression
    lr = LogisticRegression(max_iter=1000, random_state=42)
    results = evaluate_model(lr, X_train_scaled, X_test_scaled, y_train, y_test, 'LogisticRegression')
    all_results.append(results)
    
    # 4. XGBoost (if available)
    if HAS_XGB:
        xgb_model = xgb.XGBClassifier(
            n_estimators=100, 
            max_depth=5, 
            learning_rate=0.1,
            use_label_encoder=False,
            eval_metric='logloss',
            random_state=42
        )
        results = evaluate_model(xgb_model, X_train_scaled, X_test_scaled, y_train, y_test, 'XGBoost')
        all_results.append(results)
    
    # 5. Neural Network (if PyTorch available)
    if HAS_TORCH:
        results = train_neural_network(X_train_scaled, X_test_scaled, y_train, y_test, epochs=50)
        all_results.append(results)
    
    # Summary
    print("\n" + "="*60)
    print("FINAL RESULTS SUMMARY")
    print("="*60)
    
    results_df = pd.DataFrame(all_results)
    print(results_df.to_string(index=False))
    
    # Save results
    results_df.to_csv(os.path.join(OUTPUT_DIR, 'model_comparison.csv'), index=False)
    
    # Best model
    best = results_df.loc[results_df['auc'].idxmax()]
    print(f"\n🏆 Best Model: {best['model']} (AUC: {best['auc']:.4f})")
    
    # Cross-validation for best model
    print("\n--- 5-Fold Cross-Validation (Best Model) ---")
    if best['model'] == 'RandomForest':
        cv_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    elif best['model'] == 'XGBoost' and HAS_XGB:
        cv_model = xgb.XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, 
                                     use_label_encoder=False, eval_metric='logloss', random_state=42)
    else:
        cv_model = GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=42)
    
    cv_scores = cross_val_score(cv_model, X_train_scaled, y_train, cv=5, scoring='roc_auc')
    print(f"CV AUC Scores: {cv_scores}")
    print(f"Mean AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    
    print(f"\nResults saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
