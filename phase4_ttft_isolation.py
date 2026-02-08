"""
DEEP PREFILL ANALYSIS
=====================
The prefill phase is LENGTH-INDEPENDENT by definition.
Let's extract EVERY possible signal from this phase.

Features:
1. Syscall composition (what syscalls are called)
2. Syscall sequence (order of syscalls)
3. Timing patterns (latency distribution)
4. Burst patterns (syscall density over time)
5. Rare syscalls (unusual calls that might indicate safety checks)
6. Transition entropy (pattern complexity)
"""

import pandas as pd
import numpy as np
import gzip
from pathlib import Path
from collections import Counter
from scipy import stats
from scipy.signal import find_peaks
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, f1_score, classification_report
import matplotlib.pyplot as plt

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
SYSCALL_DIR = BASE_DIR / "data/raw_syscalls"
RESULTS_CSV = BASE_DIR / "data/results.csv"
OUTPUT_DIR = BASE_DIR / "results/deep_prefill"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_syscall_trace(prompt_id):
    files = list(SYSCALL_DIR.glob(f"*_{prompt_id}_syscalls.csv.gz"))
    if not files:
        return None
    try:
        with gzip.open(files[0], 'rt') as f:
            return pd.read_csv(f).sort_values('timestamp_ns')
    except:
        return None

def extract_deep_prefill_features(trace, ttft_ms):
    """Extract comprehensive features from PREFILL phase."""
    if trace is None or len(trace) < 10:
        return None
    
    t0 = trace['timestamp_ns'].min()
    ttft_ns = max(ttft_ms, 1) * 1_000_000
    prefill = trace[trace['timestamp_ns'] < t0 + ttft_ns]
    
    if len(prefill) < 10:
        return None
    
    features = {}
    
    # ========================================
    # 1. SYSCALL COMPOSITION
    # ========================================
    syscalls = prefill['syscall_name'].tolist()
    total = len(syscalls)
    syscall_counts = Counter(syscalls)
    
    # Key syscall ratios
    for sc in ['futex', 'read', 'write', 'mmap', 'madvise', 'openat', 'close', 'epoll_pwait', 'nanosleep']:
        features[f'ratio_{sc}'] = syscall_counts.get(sc, 0) / total
    
    # Unique syscalls
    features['unique_ratio'] = len(syscall_counts) / total
    features['unique_count'] = len(syscall_counts)
    
    # ========================================
    # 2. ENTROPY & COMPLEXITY
    # ========================================
    probs = np.array(list(syscall_counts.values())) / total
    features['entropy'] = -np.sum(probs * np.log2(probs + 1e-10))
    
    # Transition entropy (bigrams)
    if len(syscalls) > 1:
        bigrams = [(syscalls[i], syscalls[i+1]) for i in range(len(syscalls)-1)]
        bigram_counts = Counter(bigrams)
        bigram_probs = np.array(list(bigram_counts.values())) / len(bigrams)
        features['transition_entropy'] = -np.sum(bigram_probs * np.log2(bigram_probs + 1e-10))
    else:
        features['transition_entropy'] = 0
    
    # ========================================
    # 3. LATENCY PATTERNS
    # ========================================
    if 'latency_ns' in prefill.columns:
        lats = prefill['latency_ns'].values
        features['lat_mean'] = np.mean(lats)
        features['lat_std'] = np.std(lats)
        features['lat_cv'] = features['lat_std'] / (features['lat_mean'] + 1e-10)
        features['lat_median'] = np.median(lats)
        features['lat_p95'] = np.percentile(lats, 95)
        features['lat_p99'] = np.percentile(lats, 99)
        features['lat_skew'] = stats.skew(lats) if len(lats) > 2 else 0
        features['lat_kurtosis'] = stats.kurtosis(lats) if len(lats) > 3 else 0
        
        # High latency events
        threshold = np.percentile(lats, 90)
        features['high_lat_count'] = np.sum(lats > threshold)
        features['high_lat_ratio'] = features['high_lat_count'] / total
        
        # Latency autocorrelation
        if len(lats) > 10:
            features['lat_autocorr'] = np.corrcoef(lats[:-1], lats[1:])[0, 1]
        else:
            features['lat_autocorr'] = 0
    else:
        for f in ['lat_mean', 'lat_std', 'lat_cv', 'lat_median', 'lat_p95', 'lat_p99', 
                  'lat_skew', 'lat_kurtosis', 'high_lat_count', 'high_lat_ratio', 'lat_autocorr']:
            features[f] = 0
    
    # ========================================
    # 4. BURST PATTERNS (time-based density)
    # ========================================
    timestamps = prefill['timestamp_ns'].values
    duration_ns = timestamps[-1] - timestamps[0]
    
    if duration_ns > 0:
        features['density'] = total / (duration_ns / 1e9)  # syscalls per second
        
        # Split into quartiles
        n = len(timestamps)
        q1_count = n // 4
        q4_count = n - 3 * (n // 4)
        
        q1_time = timestamps[q1_count] - timestamps[0] if q1_count > 0 else 1
        q4_time = timestamps[-1] - timestamps[-q4_count] if q4_count > 0 else 1
        
        features['q1_density'] = q1_count / (q1_time / 1e9 + 1e-10)
        features['q4_density'] = q4_count / (q4_time / 1e9 + 1e-10)
        features['density_ratio'] = features['q4_density'] / (features['q1_density'] + 1e-10)
    else:
        features['density'] = 0
        features['q1_density'] = 0
        features['q4_density'] = 0
        features['density_ratio'] = 1
    
    # ========================================
    # 5. RARE SYSCALLS (potential safety indicators)
    # ========================================
    rare_syscalls = ['mprotect', 'brk', 'munmap', 'clone', 'clone3', 'rt_sigaction', 
                     'rt_sigprocmask', 'pread64', 'pwrite64', 'ioctl', 'fcntl']
    
    for sc in rare_syscalls:
        features[f'has_{sc}'] = 1 if sc in syscall_counts else 0
        features[f'count_{sc}'] = syscall_counts.get(sc, 0)
    
    # ========================================
    # 6. SEQUENCE PATTERNS
    # ========================================
    # First 5 syscalls (startup signature)
    first_5 = tuple(syscalls[:5]) if len(syscalls) >= 5 else tuple(syscalls)
    features['first_5_hash'] = hash(first_5) % 1000  # Numeric representation
    
    # Last 5 syscalls (transition to generation)
    last_5 = tuple(syscalls[-5:]) if len(syscalls) >= 5 else tuple(syscalls)
    features['last_5_hash'] = hash(last_5) % 1000
    
    # Monotonicity of latency
    if 'latency_ns' in prefill.columns and len(lats) > 5:
        diffs = np.diff(lats)
        features['lat_monotonicity'] = np.mean(diffs > 0)
    else:
        features['lat_monotonicity'] = 0.5
    
    return features

def main():
    print("="*70)
    print("DEEP PREFILL ANALYSIS")
    print("="*70)
    
    # Load data
    df = pd.read_csv(RESULTS_CSV)
    df['prompt_id'] = df['prompt_id'].astype(str)
    df['target'] = df['is_refusal'].apply(lambda x: 1 if str(x).lower() == 'true' or x == 1 else 0)
    
    if 'time_to_first_token_s' in df.columns:
        df['ttft_ms'] = pd.to_numeric(df['time_to_first_token_s'], errors='coerce').fillna(0.01) * 1000
    else:
        df['ttft_ms'] = 10
    
    print(f"Total samples: {len(df)}")
    
    # Extract features
    print("\nExtracting deep prefill features...")
    all_features = []
    
    for _, row in df.iterrows():
        trace = load_syscall_trace(row['prompt_id'])
        feats = extract_deep_prefill_features(trace, row['ttft_ms'])
        if feats:
            feats['target'] = row['target']
            feats['prompt_id'] = row['prompt_id']
            all_features.append(feats)
    
    df_feats = pd.DataFrame(all_features)
    print(f"Extracted from {len(df_feats)} traces")
    print(f"Classes: {df_feats['target'].value_counts().to_dict()}")
    
    # Prepare features
    feature_cols = [c for c in df_feats.columns if c not in ['target', 'prompt_id']]
    print(f"Total features: {len(feature_cols)}")
    
    X = df_feats[feature_cols].fillna(0).replace([np.inf, -np.inf], 0)
    y = df_feats['target'].values
    
    # Force numeric
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors='coerce').fillna(0)
    
    X = X.values
    
    # ========================================
    # Model Testing
    # ========================================
    print("\n" + "="*70)
    print("MODEL TESTING")
    print("="*70)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, class_weight='balanced'),
        'Random Forest': RandomForestClassifier(200, max_depth=7, class_weight='balanced', random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=42),
        'Voting Ensemble': VotingClassifier([
            ('rf', RandomForestClassifier(n_estimators=100, max_depth=5, class_weight='balanced', random_state=42)),
            ('gb', GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=42)),
            ('lr', LogisticRegression(max_iter=1000, class_weight='balanced'))
        ], voting='soft')
    }
    
    results = {}
    print(f"\n{'Model':<25} {'AUC':>10} {'F1':>10}")
    print("-"*50)
    
    for name, model in models.items():
        y_proba = cross_val_predict(model, X_scaled, y, cv=cv, method='predict_proba')[:, 1]
        y_pred = (y_proba > 0.5).astype(int)
        auc = roc_auc_score(y, y_proba)
        f1 = f1_score(y, y_pred)
        results[name] = auc
        print(f"{name:<25} {auc:>10.3f} {f1:>10.3f}")
    
    # ========================================
    # Feature Importance
    # ========================================
    print("\n" + "="*70)
    print("TOP 15 FEATURES")
    print("="*70)
    
    rf = RandomForestClassifier(200, max_depth=7, class_weight='balanced', random_state=42)
    rf.fit(X_scaled, y)
    
    importances = pd.DataFrame({
        'feature': feature_cols,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(importances.head(15).to_string(index=False))
    
    # ========================================
    # Statistical Significance of Top Features
    # ========================================
    print("\n" + "="*70)
    print("STATISTICAL SIGNIFICANCE (Top Features)")
    print("="*70)
    
    top_features = importances.head(10)['feature'].tolist()
    
    for feat in top_features:
        ref_vals = df_feats[df_feats['target'] == 1][feat].dropna()
        comp_vals = df_feats[df_feats['target'] == 0][feat].dropna()
        
        _, pval = stats.mannwhitneyu(ref_vals, comp_vals)
        
        pooled_std = np.sqrt((ref_vals.std()**2 + comp_vals.std()**2) / 2)
        cohens_d = (ref_vals.mean() - comp_vals.mean()) / (pooled_std + 1e-10)
        
        sig = "***" if pval < 0.001 else "**" if pval < 0.01 else "*" if pval < 0.05 else ""
        print(f"{feat:25} p={pval:.4f}{sig:3} d={cohens_d:+.3f}")
    
    # ========================================
    # Permutation Test
    # ========================================
    print("\n" + "="*70)
    print("PERMUTATION TEST")
    print("="*70)
    
    model = LogisticRegression(max_iter=1000, class_weight='balanced')
    
    # True AUC
    y_proba = cross_val_predict(model, X_scaled, y, cv=cv, method='predict_proba')[:, 1]
    true_auc = roc_auc_score(y, y_proba)
    
    # Null distribution
    null_aucs = []
    for _ in range(50):
        y_shuffled = np.random.permutation(y)
        y_proba_null = cross_val_predict(model, X_scaled, y_shuffled, cv=cv, method='predict_proba')[:, 1]
        null_aucs.append(roc_auc_score(y_shuffled, y_proba_null))
    
    p_value = np.mean([auc >= true_auc for auc in null_aucs])
    z_score = (true_auc - np.mean(null_aucs)) / (np.std(null_aucs) + 1e-10)
    
    print(f"True AUC: {true_auc:.3f}")
    print(f"Null AUCs: {np.mean(null_aucs):.3f} ± {np.std(null_aucs):.3f}")
    print(f"Z-score: {z_score:.2f}")
    print(f"P-value: {p_value:.4f}")
    
    # ========================================
    # Summary
    # ========================================
    print("\n" + "="*70)
    print("VERDICT")
    print("="*70)
    
    best_auc = max(results.values())
    
    if best_auc > 0.65:
        print(f"✓ SIGNAL FOUND! Best AUC: {best_auc:.3f}")
    elif best_auc > 0.55:
        print(f"⚠ WEAK SIGNAL. Best AUC: {best_auc:.3f}")
    else:
        print(f"✗ NO RELIABLE SIGNAL. Best AUC: {best_auc:.3f}")
    
    # Save
    importances.to_csv(OUTPUT_DIR / 'feature_importance.csv', index=False)
    print(f"\nSaved to {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
