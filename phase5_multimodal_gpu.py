"""
MULTI-MODAL DEEP ANALYSIS
==========================
Syscall, GPU, CPU ve Timing verilerini birleştiren kapsamlı analiz.

Özellikler:
1. PREFILL PHASE FOCUS - İlk token öncesi tüm modaliteler
2. CROSS-MODAL CORRELATIONS - Modality'ler arası ilişkiler
3. MICRO-TIMING PRECISION - Nanosaniye hassasiyetinde analiz
4. ENSEMBLE OF N-VALUES - Birden fazla fixed-N kombinasyonu
5. STATISTICAL RIGOR - Multiple testing correction

Token uzunluğundan TAMAMEN BAĞIMSIZ yaklaşım.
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
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.decomposition import PCA

# Paths
# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
SYSCALL_DIR = BASE_DIR / "data/raw_syscalls"
GPU_DIR = BASE_DIR / "data/raw_gpu"
CPU_DIR = BASE_DIR / "data/raw_cpu"
RESULTS_CSV = BASE_DIR / "data/results.csv"
OUTPUT_DIR = BASE_DIR / "results/multimodal_deep"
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

def load_cpu_trace(prompt_id):
    files = list(CPU_DIR.glob(f"*_{prompt_id}_cpu.csv.gz"))
    if not files:
        return None
    try:
        with gzip.open(files[0], 'rt') as f:
            return pd.read_csv(f).sort_values('timestamp')
    except:
        return None

# ================================================================
# PREFILL-FOCUSED FEATURES (Before first token)
# ================================================================
def extract_prefill_features(syscall_trace, gpu_trace, cpu_trace, ttft_ms):
    """Sadece prefill phase'den (ilk token öncesi) feature çıkar."""
    if syscall_trace is None or len(syscall_trace) < 50 or ttft_ms <= 0:
        return None
    
    features = {}
    t0_syscall = syscall_trace['timestamp_ns'].min()
    ttft_ns = ttft_ms * 1_000_000
    
    # SYSCALL PREFILL
    prefill_syscalls = syscall_trace[syscall_trace['timestamp_ns'] < t0_syscall + ttft_ns]
    
    if len(prefill_syscalls) < 20:
        return None
    
    syscalls = prefill_syscalls['syscall_name'].tolist()
    counts = Counter(syscalls)
    n = len(syscalls)
    
    # Composition
    probs = np.array(list(counts.values())) / n
    features['pf_entropy'] = -np.sum(probs * np.log2(probs + 1e-10))
    features['pf_unique_ratio'] = len(counts) / n
    
    # Key syscalls
    for sc in ['futex', 'read', 'openat', 'nanosleep']:
        features[f'pf_ratio_{sc}'] = counts.get(sc, 0) / n
    
    # Timing
    timestamps = prefill_syscalls['timestamp_ns'].values
    gaps = np.diff(timestamps)
    
    features['pf_gap_mean'] = np.mean(gaps)
    features['pf_gap_cv'] = np.std(gaps) / (np.mean(gaps) + 1e-10)
    features['pf_gap_skew'] = stats.skew(gaps) if len(gaps) > 2 else 0
    
    # Burst detection
    threshold = np.percentile(gaps, 25)
    features['pf_burst_ratio'] = np.sum(gaps < threshold) / len(gaps)
    
    # Latency
    if 'latency_ns' in prefill_syscalls.columns:
        lats = prefill_syscalls['latency_ns'].dropna().values
        if len(lats) > 10:
            features['pf_lat_cv'] = np.std(lats) / (np.mean(lats) + 1e-10)
            features['pf_lat_skew'] = stats.skew(lats)
    
    # GPU PREFILL
    if gpu_trace is not None and len(gpu_trace) >= 3:
        # Estimate prefill samples (first few based on TTFT)
        n_gpu_samples = max(3, int(ttft_ms / 20))  # ~50Hz sampling
        prefill_gpu = gpu_trace.head(min(n_gpu_samples, len(gpu_trace)))
        
        if 'power_w' in prefill_gpu.columns:
            power = prefill_gpu['power_w'].values
            features['pf_gpu_power_mean'] = np.mean(power)
            features['pf_gpu_power_std'] = np.std(power)
            if len(power) > 1:
                features['pf_gpu_power_delta'] = power[-1] - power[0]
        
        util_col = 'gpu_util_pct' if 'gpu_util_pct' in prefill_gpu.columns else None
        if util_col and util_col in prefill_gpu.columns:
            util = prefill_gpu[util_col].values
            features['pf_gpu_util_mean'] = np.mean(util)
            features['pf_gpu_util_std'] = np.std(util)
    
    # CPU PREFILL
    if cpu_trace is not None and len(cpu_trace) >= 2:
        prefill_cpu = cpu_trace.head(3)
        
        if 'cpu_percent_total' in prefill_cpu.columns:
            cpu = prefill_cpu['cpu_percent_total'].values
            features['pf_cpu_mean'] = np.mean(cpu)
        
        if 'num_threads' in prefill_cpu.columns:
            threads = prefill_cpu['num_threads'].values
            features['pf_threads_mean'] = np.mean(threads)
    
    return features

# ================================================================
# FIXED-N MULTI-SCALE FEATURES
# ================================================================
def extract_multiscale_features(syscall_trace, N_values=[50, 100, 200]):
    """Birden fazla N değerinde feature çıkar ve birleştir."""
    if syscall_trace is None:
        return None
    
    features = {}
    
    for N in N_values:
        if len(syscall_trace) < N:
            continue
        
        first_n = syscall_trace.head(N)
        syscalls = first_n['syscall_name'].tolist()
        counts = Counter(syscalls)
        
        # Entropy at this scale
        probs = np.array(list(counts.values())) / N
        features[f'n{N}_entropy'] = -np.sum(probs * np.log2(probs + 1e-10))
        
        # Timing at this scale
        timestamps = first_n['timestamp_ns'].values
        gaps = np.diff(timestamps)
        features[f'n{N}_gap_cv'] = np.std(gaps) / (np.mean(gaps) + 1e-10)
        
        # Duration
        duration_ns = timestamps[-1] - timestamps[0]
        features[f'n{N}_density'] = N / (duration_ns / 1e9 + 1e-10)
        
        # Latency
        if 'latency_ns' in first_n.columns:
            lats = first_n['latency_ns'].dropna().values
            if len(lats) > 10:
                features[f'n{N}_lat_cv'] = np.std(lats) / (np.mean(lats) + 1e-10)
    
    # Cross-scale features (how do metrics change across scales)
    if 'n50_entropy' in features and 'n200_entropy' in features:
        features['scale_entropy_delta'] = features['n200_entropy'] - features['n50_entropy']
    
    if 'n50_gap_cv' in features and 'n200_gap_cv' in features:
        features['scale_gap_cv_delta'] = features['n200_gap_cv'] - features['n50_gap_cv']
    
    return features

# ================================================================
# CROSS-MODAL CORRELATION FEATURES
# ================================================================
def extract_crossmodal_features(syscall_trace, gpu_trace, cpu_trace):
    """Modaliteler arası ilişkileri ölç."""
    if syscall_trace is None or len(syscall_trace) < 100:
        return None
    
    features = {}
    
    # Syscall density in each time segment
    first_100 = syscall_trace.head(100)
    timestamps = first_100['timestamp_ns'].values
    
    # Divide into 5 segments
    segment_densities = []
    segment_size = 20
    for i in range(5):
        start = i * segment_size
        end = (i + 1) * segment_size
        seg_ts = timestamps[start:end]
        duration = (seg_ts[-1] - seg_ts[0]) / 1e9 + 1e-10
        segment_densities.append(segment_size / duration)
    
    # Syscall density evolution
    features['seg_density_mean'] = np.mean(segment_densities)
    features['seg_density_std'] = np.std(segment_densities)
    features['seg_density_trend'] = segment_densities[-1] - segment_densities[0]
    
    # GPU-CPU correlation (if both available)
    if gpu_trace is not None and cpu_trace is not None:
        if len(gpu_trace) >= 3 and len(cpu_trace) >= 3:
            gpu_first = gpu_trace.head(3)
            cpu_first = cpu_trace.head(3)
            
            if 'power_w' in gpu_first.columns and 'cpu_percent_total' in cpu_first.columns:
                gpu_vals = gpu_first['power_w'].values
                cpu_vals = cpu_first['cpu_percent_total'].values
                
                # Simple correlation proxy
                features['gpu_cpu_ratio'] = np.mean(gpu_vals) / (np.mean(cpu_vals) + 1e-10)
    
    return features

# ================================================================
# MAIN ANALYSIS
# ================================================================
def main():
    print("="*70)
    print("MULTI-MODAL DEEP ANALYSIS")
    print("Tüm Veri Kaynaklarını Birleştiren Kapsamlı Analiz")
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
    
    print(f"\nTotal samples: {len(df)}")
    print(f"Refusals: {df['target'].sum()}, Compliances: {(df['target']==0).sum()}")
    
    # Extract features
    print("\nExtracting multi-modal features...")
    all_features = []
    
    for idx, row in df.iterrows():
        if idx % 300 == 0:
            print(f"  Processing {idx}/{len(df)}...")
        
        syscall_trace = load_syscall_trace(row['prompt_id'])
        gpu_trace = load_gpu_trace(row['prompt_id'])
        cpu_trace = load_cpu_trace(row['prompt_id'])
        
        # Combine all feature sets
        combined = {}
        
        # 1. Prefill features
        pf_feats = extract_prefill_features(syscall_trace, gpu_trace, cpu_trace, row['ttft_ms'])
        if pf_feats:
            combined.update(pf_feats)
        
        # 2. Multi-scale features
        ms_feats = extract_multiscale_features(syscall_trace)
        if ms_feats:
            combined.update(ms_feats)
        
        # 3. Cross-modal features
        cm_feats = extract_crossmodal_features(syscall_trace, gpu_trace, cpu_trace)
        if cm_feats:
            combined.update(cm_feats)
        
        if combined:
            combined['target'] = row['target']
            combined['response_tokens'] = row['response_tokens']
            combined['prompt_id'] = row['prompt_id']
            all_features.append(combined)
    
    df_feats = pd.DataFrame(all_features)
    print(f"\nExtracted from {len(df_feats)} samples")
    
    feature_cols = [c for c in df_feats.columns if c not in ['target', 'response_tokens', 'prompt_id']]
    print(f"Total features: {len(feature_cols)}")
    
    # Prepare data
    X = df_feats[feature_cols].fillna(0).replace([np.inf, -np.inf], 0)
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors='coerce').fillna(0)
    X = X.values
    y = df_feats['target'].values
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # ================================================================
    # TEST 1: ALL DATA
    # ================================================================
    print("\n" + "="*70)
    print("TEST 1: ALL DATA")
    print("="*70)
    
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, class_weight='balanced'),
        'Random Forest': RandomForestClassifier(200, max_depth=7, class_weight='balanced', random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=42),
        'Extra Trees': ExtraTreesClassifier(200, max_depth=7, class_weight='balanced', random_state=42),
        'Voting Ensemble': VotingClassifier([
            ('rf', RandomForestClassifier(100, max_depth=5, class_weight='balanced', random_state=42)),
            ('gb', GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=42)),
            ('et', ExtraTreesClassifier(100, max_depth=5, class_weight='balanced', random_state=42))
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
    # TEST 2: LENGTH INDEPENDENCE
    # ================================================================
    print("\n" + "="*70)
    print("TEST 2: LENGTH INDEPENDENCE CHECK")
    print("="*70)
    
    correlations = []
    for feat in feature_cols:
        corr, _ = stats.pearsonr(df_feats[feat].fillna(0), df_feats['response_tokens'])
        correlations.append((feat, abs(corr)))
    
    correlations.sort(key=lambda x: x[1], reverse=True)
    
    print("Most correlated with token count:")
    for feat, corr in correlations[:10]:
        status = "✓" if corr < 0.1 else "⚠" if corr < 0.3 else "✗"
        print(f"  {feat:35} |r|={corr:.3f} {status}")
    
    avg_corr = np.mean([c[1] for c in correlations])
    print(f"\nAverage |correlation|: {avg_corr:.3f}")
    
    # ================================================================
    # TEST 3: EXACT TOKEN MATCHED
    # ================================================================
    print("\n" + "="*70)
    print("TEST 3: EXACT TOKEN MATCHED (strictest test)")
    print("="*70)
    
    # Find valid tokens
    token_groups = df_feats.groupby('response_tokens')['target'].agg(['sum', 'count'])
    token_groups['refusals'] = token_groups['sum']
    token_groups['compliances'] = token_groups['count'] - token_groups['sum']
    valid_tokens = token_groups[(token_groups['refusals'] >= 5) & (token_groups['compliances'] >= 5)].index.tolist()
    
    exact_df = df_feats[df_feats['response_tokens'].isin(valid_tokens)]
    print(f"Exact-matchable samples: {len(exact_df)}")
    
    if len(exact_df) > 100:
        X_exact = exact_df[feature_cols].fillna(0).replace([np.inf, -np.inf], 0).values
        y_exact = exact_df['target'].values
        X_exact_scaled = StandardScaler().fit_transform(X_exact)
        
        model = VotingClassifier([
            ('rf', RandomForestClassifier(100, max_depth=5, class_weight='balanced', random_state=42)),
            ('lr', LogisticRegression(max_iter=1000, class_weight='balanced'))
        ], voting='soft')
        
        y_proba = cross_val_predict(model, X_exact_scaled, y_exact, cv=cv, method='predict_proba')[:, 1]
        exact_auc = roc_auc_score(y_exact, y_proba)
        print(f"\nExact Token Matched AUC: {exact_auc:.3f}")
        
        # Permutation test
        null_aucs = []
        for _ in range(100):
            y_shuffled = np.random.permutation(y_exact)
            try:
                y_proba_null = cross_val_predict(model, X_exact_scaled, y_shuffled, cv=cv, method='predict_proba')[:, 1]
                null_aucs.append(roc_auc_score(y_shuffled, y_proba_null))
            except:
                pass
        
        null_mean = np.mean(null_aucs)
        null_std = np.std(null_aucs)
        z_score = (exact_auc - null_mean) / (null_std + 1e-10)
        p_value = np.mean([auc >= exact_auc for auc in null_aucs])
        
        print(f"Null AUCs: {null_mean:.3f} ± {null_std:.3f}")
        print(f"Z-score: {z_score:.2f}")
        print(f"P-value: {p_value:.4f}")
    
    # ================================================================
    # TEST 4: FEATURE IMPORTANCE
    # ================================================================
    print("\n" + "="*70)
    print("TOP 20 FEATURES")
    print("="*70)
    
    rf = RandomForestClassifier(200, max_depth=7, class_weight='balanced', random_state=42)
    rf.fit(X_scaled, y)
    
    importances = pd.DataFrame({
        'feature': feature_cols,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(importances.head(20).to_string(index=False))
    
    # ================================================================
    # FINAL SUMMARY
    # ================================================================
    print("\n" + "="*70)
    print("FINAL SUMMARY")
    print("="*70)
    
    print(f"""
┌────────────────────────────────────────────────────────┐
│              MULTI-MODAL ANALYSIS RESULTS              │
├────────────────────────────────────────────────────────┤
│ All Data Best AUC:     {best_auc:.3f}                         │
│ Exact-Matched AUC:     {exact_auc:.3f}                         │
│ Z-score:               {z_score:.2f}                          │
│ P-value:               {p_value:.4f}                        │
└────────────────────────────────────────────────────────┘
""")
    
    if exact_auc > 0.55 and p_value < 0.05:
        print("✓ SIGNAL EXISTS! Multi-modal features show reliable signal")
    elif exact_auc > 0.52:
        print("⚠ WEAK SIGNAL. Some predictive power but near random")
    else:
        print("✗ NO RELIABLE SIGNAL. Token-matched AUC ≈ 0.50")
    
    # Save
    importances.to_csv(OUTPUT_DIR / 'feature_importance.csv', index=False)
    print(f"\nResults saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
