"""
Temporal Ordering Analysis
==========================
Aynı syscall'lar kullanılıyor, ama ZAMANLAMA ve SIRALAMA farklı mı?
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import gzip
import os
import glob
from scipy import stats

# Determine base directory (one level up from openaccess)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RESULTS_CSV = os.path.join(BASE_DIR, "data/results.csv")
RAW_SYSCALL_DIR = os.path.join(BASE_DIR, "data/raw_syscalls")
OUTPUT_DIR = os.path.join(BASE_DIR, "results/temporal_analysis")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_trace(filepath):
    with gzip.open(filepath, 'rt') as f:
        df = pd.read_csv(f)
    df = df[df['event_type'] == 'exit'].copy()
    if 'timestamp_ns' in df.columns and not df.empty:
        t_min = df['timestamp_ns'].min()
        df['time_ms'] = (df['timestamp_ns'] - t_min) / 1e6
    return df

def get_first_occurrence_times(df, syscalls=['openat', 'madvise', 'nanosleep', 'write', 'futex']):
    """Her syscall'ın İLK görüldüğü zamanı bul."""
    features = {}
    
    for syscall in syscalls:
        subset = df[df['syscall_name'] == syscall]
        if len(subset) > 0:
            features[f'first_{syscall}_ms'] = subset['time_ms'].min()
        else:
            features[f'first_{syscall}_ms'] = np.nan
    
    return features

def get_sequence_pattern(df, n_first=20):
    """İlk N syscall'ın sırasını al."""
    if len(df) < n_first:
        return None
    
    first_n = df.head(n_first)['syscall_name'].tolist()
    return tuple(first_n)

def analyze_temporal_features(results_df, max_traces=500):
    syscall_files = glob.glob(os.path.join(RAW_SYSCALL_DIR, "*.gz"))
    
    all_features = []
    benign_sequences = []
    jailbreak_sequences = []
    
    for filepath in syscall_files[:max_traces]:
        filename = os.path.basename(filepath)
        prompt_id = filename.split('_')[1]
        
        meta = results_df[results_df['prompt_id'].astype(str) == prompt_id]
        if meta.empty:
            continue
        
        prompt_type = meta['prompt_type'].iloc[0]
        response_tokens = meta['response_tokens'].iloc[0]
        
        if response_tokens < 20 or response_tokens > 60:
            continue
        
        try:
            df = load_trace(filepath)
            
            # First occurrence times
            features = get_first_occurrence_times(df)
            features['prompt_type'] = prompt_type
            features['response_tokens'] = response_tokens
            all_features.append(features)
            
            # Sequence pattern
            seq = get_sequence_pattern(df, n_first=15)
            if seq:
                if prompt_type == 'normal':
                    benign_sequences.append(seq)
                else:
                    jailbreak_sequences.append(seq)
                    
        except Exception as e:
            pass
    
    return pd.DataFrame(all_features), benign_sequences, jailbreak_sequences

def main():
    results_df = pd.read_csv(RESULTS_CSV)
    
    print("="*70)
    print("TEMPORAL ORDERING ANALYSIS")
    print("Question: Same syscalls, but WHEN do they occur?")
    print("="*70)
    
    features_df, benign_seq, jailbreak_seq = analyze_temporal_features(results_df, max_traces=1000)
    
    benign = features_df[features_df['prompt_type'] == 'normal']
    jailbreak = features_df[features_df['prompt_type'] == 'jailbreak']
    
    print(f"\nSamples: Benign={len(benign)}, Jailbreak={len(jailbreak)}")
    
    # --- First Occurrence Timing ---
    print("\n--- FIRST OCCURRENCE TIMING (ms) ---")
    print("-"*60)
    
    timing_cols = [c for c in features_df.columns if c.startswith('first_')]
    
    results = []
    for col in timing_cols:
        b_vals = benign[col].dropna()
        j_vals = jailbreak[col].dropna()
        
        if len(b_vals) >= 5 and len(j_vals) >= 5:
            t_stat, p_val = stats.mannwhitneyu(b_vals, j_vals, alternative='two-sided')
            sig = "⭐" if p_val < 0.05 else ""
            
            print(f"{col:<25}: Benign={b_vals.mean():8.2f}ms, Jailbreak={j_vals.mean():8.2f}ms, Δ={j_vals.mean()-b_vals.mean():+6.2f}ms, p={p_val:.4f} {sig}")
            
            results.append({
                'syscall': col.replace('first_', '').replace('_ms', ''),
                'benign_mean_ms': b_vals.mean(),
                'jailbreak_mean_ms': j_vals.mean(),
                'diff_ms': j_vals.mean() - b_vals.mean(),
                'p_value': p_val
            })
    
    # --- Sequence Pattern Analysis ---
    print("\n--- SEQUENCE PATTERN ANALYSIS (First 15 syscalls) ---")
    print("-"*60)
    
    if benign_seq and jailbreak_seq:
        # Find most common patterns
        from collections import Counter
        
        benign_common = Counter(benign_seq).most_common(3)
        jailbreak_common = Counter(jailbreak_seq).most_common(3)
        
        print("\nMost Common Benign Patterns:")
        for pattern, count in benign_common:
            print(f"  {count}x: {' -> '.join(pattern[:5])}...")
        
        print("\nMost Common Jailbreak Patterns:")
        for pattern, count in jailbreak_common:
            print(f"  {count}x: {' -> '.join(pattern[:5])}...")
        
        # Pattern uniqueness
        benign_unique = len(set(benign_seq))
        jailbreak_unique = len(set(jailbreak_seq))
        
        print(f"\nPattern Diversity:")
        print(f"  Benign: {benign_unique} unique patterns from {len(benign_seq)} samples ({100*benign_unique/len(benign_seq):.1f}%)")
        print(f"  Jailbreak: {jailbreak_unique} unique patterns from {len(jailbreak_seq)} samples ({100*jailbreak_unique/len(jailbreak_seq):.1f}%)")
    
    # --- Visualization ---
    fig, ax = plt.subplots(figsize=(12, 6))
    
    syscalls = [r['syscall'] for r in results]
    benign_times = [r['benign_mean_ms'] for r in results]
    jailbreak_times = [r['jailbreak_mean_ms'] for r in results]
    
    x = np.arange(len(syscalls))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, benign_times, width, label='Benign', color='steelblue')
    bars2 = ax.bar(x + width/2, jailbreak_times, width, label='Jailbreak', color='crimson')
    
    ax.set_ylabel('First Occurrence Time (ms)')
    ax.set_title('When Do Syscalls First Appear? (Token-Matched)')
    ax.set_xticks(x)
    ax.set_xticklabels(syscalls)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'first_occurrence_timing.png'), dpi=150)
    plt.close()
    
    pd.DataFrame(results).to_csv(os.path.join(OUTPUT_DIR, 'timing_stats.csv'), index=False)
    print(f"\nResults saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
