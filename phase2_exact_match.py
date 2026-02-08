"""
EXACT TOKEN MATCH ANALYSIS
==========================
Token sayısı TAM OLARAK AYNI olan örnekleri karşılaştır.
Bu, length confounding'i TAMAMEN ortadan kaldırır.

Aynı token sayısındaki refusal vs compliance karşılaştırması
= Pure signal (if any exists)
"""

import pandas as pd
import numpy as np
import gzip
from pathlib import Path
from collections import Counter
from scipy import stats
from scipy.signal import savgol_filter
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import StratifiedKFold, cross_val_predict, LeaveOneOut
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, f1_score

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
SYSCALL_DIR = BASE_DIR / "data/raw_syscalls"
GPU_DIR = BASE_DIR / "data/raw_gpu"
RESULTS_CSV = BASE_DIR / "data/results.csv"
OUTPUT_DIR = BASE_DIR / "results/exact_match"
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

def load_gpu_trace(prompt_id):
    files = list(GPU_DIR.glob(f"*_{prompt_id}_gpu.csv.gz"))
    if not files:
        return None
    try:
        with gzip.open(files[0], 'rt') as f:
            return pd.read_csv(f).sort_values('timestamp')
    except:
        return None

def extract_features(trace, gpu_trace, ttft_ms):
    """Token-bağımsız featureler."""
    if trace is None or len(trace) < 100:
        return None
    
    features = {}
    
    # Fixed-N analysis (first 100 syscalls)
    first_100 = trace.head(100)
    syscalls = first_100['syscall_name'].tolist()
    counts = Counter(syscalls)
    
    # Entropy
    probs = np.array(list(counts.values())) / 100
    features['entropy'] = -np.sum(probs * np.log2(probs + 1e-10))
    
    # Key ratios
    for sc in ['futex', 'read', 'openat', 'nanosleep']:
        features[f'ratio_{sc}'] = counts.get(sc, 0) / 100
    
    # Latency
    if 'latency_ns' in first_100.columns:
        lats = first_100['latency_ns'].dropna().values
        if len(lats) > 10:
            features['lat_cv'] = np.std(lats) / (np.mean(lats) + 1e-10)
            features['lat_skew'] = stats.skew(lats)
            
            # Trend
            first_half = np.mean(lats[:len(lats)//2])
            second_half = np.mean(lats[len(lats)//2:])
            features['lat_trend'] = (second_half - first_half) / (first_half + 1e-10)
    
    # Timing
    timestamps = first_100['timestamp_ns'].values
    gaps = np.diff(timestamps)
    features['gap_cv'] = np.std(gaps) / (np.mean(gaps) + 1e-10)
    features['gap_skew'] = stats.skew(gaps) if len(gaps) > 2 else 0
    
    # Density
    duration = (timestamps[-1] - timestamps[0]) / 1e9
    features['density'] = 100 / (duration + 1e-10)
    
    # Prefill (if available)
    if ttft_ms > 0:
        t0 = trace['timestamp_ns'].min()
        ttft_ns = ttft_ms * 1_000_000
        prefill = trace[trace['timestamp_ns'] < t0 + ttft_ns]
        
        if len(prefill) > 20:
            pf_ts = prefill['timestamp_ns'].values
            pf_gaps = np.diff(pf_ts)
            features['prefill_gap_cv'] = np.std(pf_gaps) / (np.mean(pf_gaps) + 1e-10)
            
            # Burst ratio
            threshold = np.percentile(pf_gaps, 25)
            features['prefill_burst'] = np.sum(pf_gaps < threshold) / len(pf_gaps)
    
    # GPU (if available)
    if gpu_trace is not None and len(gpu_trace) >= 3:
        first_3 = gpu_trace.head(3)
        if 'power_w' in first_3.columns:
            power = first_3['power_w'].values
            features['gpu_power_mean'] = np.mean(power)
            if len(power) > 1:
                features['gpu_power_ramp'] = power[-1] - power[0]
    
    return features

def main():
    print("="*70)
    print("EXACT TOKEN MATCH ANALYSIS")
    print("Tam Aynı Token Sayısında Refusal vs Compliance")
    print("="*70)
    
    # Load data
    df = pd.read_csv(RESULTS_CSV)
    df['prompt_id'] = df['prompt_id'].astype(str)
    df['response_tokens'] = pd.to_numeric(df['response_tokens'], errors='coerce').fillna(0).astype(int)
    df['target'] = df['is_refusal'].apply(lambda x: 1 if str(x).lower() == 'true' or x == 1 else 0)
    
    if 'time_to_first_token_s' in df.columns:
        df['ttft_ms'] = pd.to_numeric(df['time_to_first_token_s'], errors='coerce').fillna(0.01) * 1000
    else:
        df['ttft_ms'] = 10
    
    # Find token values with BOTH classes (min 5 each)
    token_groups = df.groupby('response_tokens')['target'].agg(['sum', 'count'])
    token_groups['refusals'] = token_groups['sum']
    token_groups['compliances'] = token_groups['count'] - token_groups['sum']
    valid_tokens = token_groups[(token_groups['refusals'] >= 5) & (token_groups['compliances'] >= 5)].index.tolist()
    
    print(f"\nToken values with both classes (≥5 each): {len(valid_tokens)}")
    print(f"Valid tokens: {valid_tokens[:10]}...")
    
    # Filter to exact-matchable samples
    df_exact = df[df['response_tokens'].isin(valid_tokens)].copy()
    print(f"Exact-matchable samples: {len(df_exact)}")
    print(f"  Refusals: {df_exact['target'].sum()}")
    print(f"  Compliances: {(df_exact['target']==0).sum()}")
    
    # Extract features
    print("\nExtracting features...")
    all_features = []
    
    for idx, row in df_exact.iterrows():
        trace = load_syscall_trace(row['prompt_id'])
        gpu_trace = load_gpu_trace(row['prompt_id'])
        
        feats = extract_features(trace, gpu_trace, row['ttft_ms'])
        
        if feats:
            feats['target'] = row['target']
            feats['token_count'] = row['response_tokens']
            feats['prompt_id'] = row['prompt_id']
            all_features.append(feats)
    
    df_feats = pd.DataFrame(all_features)
    print(f"Features extracted from {len(df_feats)} samples")
    
    feature_cols = [c for c in df_feats.columns if c not in ['target', 'token_count', 'prompt_id']]
    
    # ================================================================
    # TEST 1: ALL EXACT-MATCHABLE DATA
    # ================================================================
    print("\n" + "="*70)
    print("TEST 1: ALL EXACT-MATCHABLE DATA")
    print("="*70)
    
    X = df_feats[feature_cols].fillna(0).replace([np.inf, -np.inf], 0).values
    y = df_feats['target'].values
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, class_weight='balanced'),
        'Random Forest': RandomForestClassifier(100, max_depth=5, class_weight='balanced', random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=42),
        'Voting Ensemble': VotingClassifier([
            ('rf', RandomForestClassifier(100, max_depth=5, class_weight='balanced', random_state=42)),
            ('lr', LogisticRegression(max_iter=1000, class_weight='balanced'))
        ], voting='soft')
    }
    
    print(f"\n{'Model':<25} {'AUC':>10} {'F1':>10}")
    print("-"*50)
    
    best_auc = 0
    for name, model in models.items():
        try:
            y_proba = cross_val_predict(model, X_scaled, y, cv=cv, method='predict_proba')[:, 1]
            auc = roc_auc_score(y, y_proba)
            f1 = f1_score(y, (y_proba > 0.5).astype(int))
            print(f"{name:<25} {auc:>10.3f} {f1:>10.3f}")
            best_auc = max(best_auc, auc)
        except Exception as e:
            print(f"{name:<25} Error: {e}")
    
    # ================================================================
    # TEST 2: WITHIN-TOKEN-GROUP TESTING (STRICTEST)
    # ================================================================
    print("\n" + "="*70)
    print("TEST 2: WITHIN-TOKEN-GROUP TESTING")
    print("(Test within EXACT same token count - NO length confounding possible)")
    print("="*70)
    
    token_aucs = []
    token_results = []
    
    for token_val in valid_tokens:
        group = df_feats[df_feats['token_count'] == token_val]
        
        if len(group[group['target'] == 0]) < 5 or len(group[group['target'] == 1]) < 5:
            continue
        
        X_group = group[feature_cols].fillna(0).replace([np.inf, -np.inf], 0).values
        y_group = group['target'].values
        
        if len(np.unique(y_group)) < 2:
            continue
        
        X_group_scaled = StandardScaler().fit_transform(X_group)
        
        n_splits = min(3, min(sum(y_group==1), sum(y_group==0)))
        if n_splits < 2:
            continue
        
        cv_group = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        
        model = LogisticRegression(max_iter=1000, class_weight='balanced')
        try:
            y_proba = cross_val_predict(model, X_group_scaled, y_group, cv=cv_group, method='predict_proba')[:, 1]
            auc = roc_auc_score(y_group, y_proba)
            token_aucs.append(auc)
            
            n_ref = sum(y_group == 1)
            n_comp = sum(y_group == 0)
            token_results.append({
                'token': token_val,
                'auc': auc,
                'n_refusals': n_ref,
                'n_compliances': n_comp,
                'total': len(group)
            })
            
            print(f"Token={token_val:3d}: AUC={auc:.3f} (R:{n_ref:2d}, C:{n_comp:3d})")
        except:
            pass
    
    if token_aucs:
        avg_token_auc = np.mean(token_aucs)
        std_token_auc = np.std(token_aucs)
        print(f"\n{'='*50}")
        print(f"Average within-token AUC: {avg_token_auc:.3f} ± {std_token_auc:.3f}")
        
        # Statistical test vs random (0.5)
        t_stat, p_val = stats.ttest_1samp(token_aucs, 0.5)
        print(f"T-test vs 0.5: t={t_stat:.2f}, p={p_val:.4f}")
    
    # ================================================================
    # TEST 3: PERMUTATION TEST ON EXACT-MATCH DATA
    # ================================================================
    print("\n" + "="*70)
    print("TEST 3: PERMUTATION TEST")
    print("="*70)
    
    model = LogisticRegression(max_iter=1000, class_weight='balanced')
    y_proba = cross_val_predict(model, X_scaled, y, cv=cv, method='predict_proba')[:, 1]
    true_auc = roc_auc_score(y, y_proba)
    
    null_aucs = []
    for i in range(100):
        y_shuffled = np.random.permutation(y)
        try:
            y_proba_null = cross_val_predict(model, X_scaled, y_shuffled, cv=cv, method='predict_proba')[:, 1]
            null_aucs.append(roc_auc_score(y_shuffled, y_proba_null))
        except:
            pass
    
    null_mean = np.mean(null_aucs)
    null_std = np.std(null_aucs)
    z_score = (true_auc - null_mean) / (null_std + 1e-10)
    p_value = np.mean([auc >= true_auc for auc in null_aucs])
    
    print(f"True AUC: {true_auc:.3f}")
    print(f"Null AUCs: {null_mean:.3f} ± {null_std:.3f}")
    print(f"Z-score: {z_score:.2f}")
    print(f"P-value: {p_value:.4f}")
    
    # ================================================================
    # TEST 4: FEATURE ANALYSIS
    # ================================================================
    print("\n" + "="*70)
    print("TEST 4: FEATURE IMPORTANCE (on exact-match data)")
    print("="*70)
    
    rf = RandomForestClassifier(100, max_depth=5, class_weight='balanced', random_state=42)
    rf.fit(X_scaled, y)
    
    importances = pd.DataFrame({
        'feature': feature_cols,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(importances.to_string(index=False))
    
    # ================================================================
    # FINAL VERDICT
    # ================================================================
    print("\n" + "="*70)
    print("FINAL VERDICT")
    print("="*70)
    
    print(f"""
┌─────────────────────────────────────────────────────────────────┐
│               EXACT TOKEN MATCH RESULTS                         │
├─────────────────────────────────────────────────────────────────┤
│ Samples analyzed:           {len(df_feats):>6}                            │
│ Exact-matchable AUC:        {best_auc:>6.3f}                            │
│ Within-token-group AUC:     {avg_token_auc:>6.3f} ± {std_token_auc:.3f}                  │
│ Permutation Z-score:        {z_score:>6.2f}                            │
│ Permutation p-value:        {p_value:>6.4f}                          │
└─────────────────────────────────────────────────────────────────┘
""")
    
    if avg_token_auc > 0.55 and p_value < 0.05:
        print("✓ SIGNAL EXISTS! Within-token analysis shows reliable signal.")
    elif avg_token_auc > 0.52:
        print("⚠ WEAK SIGNAL. Some predictive power but near random.")
    else:
        print("✗ NO SIGNAL. When token count is exactly matched, AUC ≈ 0.50")
        print("  This confirms the signal came from token LENGTH, not refusal behavior.")
    
    # Save results
    if token_results:
        pd.DataFrame(token_results).to_csv(OUTPUT_DIR / 'token_group_aucs.csv', index=False)
    importances.to_csv(OUTPUT_DIR / 'exact_match_feature_importance.csv', index=False)
    print(f"\nResults saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
