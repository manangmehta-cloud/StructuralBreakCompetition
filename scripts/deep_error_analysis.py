"""
Deep Error Pattern Analysis with Stationarity Testing

This script:
1. Tests stationarity (ADF test) for each series
2. Correlates prediction errors with series characteristics
3. Identifies patterns in false positives/negatives
4. Saves domain characteristics
5. Recommends alternative models based on literature
"""
import os
import sys
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, confusion_matrix
import seaborn as sns
from scipy import stats

# Add submission dir to path
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(base_dir, 'submission'))

from features import extract_features_with_contagion as extract_features

def adf_test(series):
    """Augmented Dickey-Fuller test for stationarity. Returns p-value."""
    if len(series) < 10:
        return np.nan
    try:
        from statsmodels.tsa.stattools import adfuller
        result = adfuller(series, autolag='AIC')
        return result[1]  # p-value
    except:
        return np.nan

def deep_error_analysis():
    print("=== Deep Error Pattern Analysis ===\n")
    
    data_dir = os.path.join(base_dir, "data")
    X_path = os.path.join(data_dir, "X_train.parquet")
    y_path = os.path.join(data_dir, "y_train.parquet")
    
    print("Loading data...")
    X_train = pd.read_parquet(X_path, engine='fastparquet', index=False)
    y_train = pd.read_parquet(y_path, engine='fastparquet')
    
    print("Extracting features...")
    features = extract_features(X_train)
    
    # Align
    common_ids = features.index.intersection(y_train.index)
    X_feat = features.loc[common_ids].fillna(0)
    y_target = y_train.loc[common_ids, "structural_breakpoint"].astype(int)
    
    # Econometric composite prediction
    econ_cols = ['ttest_score', 'mannwhitney_score', 'levene_score', 'ansari_score', 'mood_score', 'ks_stat', 'wasserstein']
    econ_preds = X_feat[econ_cols].fillna(0.5).mean(axis=1)
    binary_preds = (econ_preds > 0.5).astype(int)
    
    # Calculate domain characteristics for ALL series
    print("\nCalculating domain characteristics for all series...")
    
    domain_data = []
    
    for i, uid in enumerate(common_ids):
        if i % 1000 == 0:
            print(f"  Processing {i}/{len(common_ids)}...")
        
        if 'id' in X_train.columns:
            group = X_train[X_train['id'] == uid]
        else:
            group = X_train.loc[[uid]]
        
        v0 = group[group['period'] == 0]['value'].values
        v1 = group[group['period'] == 1]['value'].values
        full_series = np.concatenate([v0, v1])
        
        if len(full_series) < 20:
            continue
        
        # Stationarity Test (ADF)
        adf_pval = adf_test(full_series)
        is_stationary = adf_pval < 0.05 if not np.isnan(adf_pval) else None
        
        # Calculate characteristics
        returns = np.diff(full_series) / (np.abs(full_series[:-1]) + 1e-8)
        
        stats_dict = {
            'id': uid,
            'length': len(full_series),
            'mean': np.mean(full_series),
            'std': np.std(full_series),
            'cv': np.std(full_series) / (np.abs(np.mean(full_series)) + 1e-8),  # Coefficient of variation
            'skewness': pd.Series(full_series).skew(),
            'kurtosis': pd.Series(full_series).kurtosis(),
            'adf_pval': adf_pval,
            'is_stationary': is_stationary,
            'autocorr_lag1': pd.Series(full_series).autocorr(lag=1) if len(full_series) > 2 else np.nan,
            'return_volatility': np.std(returns) if len(returns) > 0 else np.nan,
            'return_kurtosis': pd.Series(returns).kurtosis() if len(returns) > 1 else np.nan,
            # Predictions and labels
            'true_label': y_target.loc[uid],
            'pred_prob': econ_preds.loc[uid],
            'pred_binary': binary_preds.loc[uid],
            'is_correct': (binary_preds.loc[uid] == y_target.loc[uid])
        }
        
        # Classify error type
        if stats_dict['is_correct']:
            stats_dict['error_type'] = 'Correct'
        elif stats_dict['pred_binary'] == 1 and stats_dict['true_label'] == 0:
            stats_dict['error_type'] = 'False Positive'
        else:
            stats_dict['error_type'] = 'False Negative'
        
        domain_data.append(stats_dict)
    
    df = pd.DataFrame(domain_data)
    
    print("\n" + "="*60)
    print("=== STATIONARITY ANALYSIS ===")
    print("="*60)
    
    # Stationarity vs Accuracy
    stationary_df = df[df['is_stationary'] == True]
    nonstat_df = df[df['is_stationary'] == False]
    
    print(f"\nStationary Series: {len(stationary_df)} ({len(stationary_df)/len(df)*100:.1f}%)")
    print(f"  Accuracy: {stationary_df['is_correct'].mean()*100:.2f}%")
    print(f"  False Positives: {(stationary_df['error_type'] == 'False Positive').sum()}")
    print(f"  False Negatives: {(stationary_df['error_type'] == 'False Negative').sum()}")
    
    print(f"\nNon-Stationary Series: {len(nonstat_df)} ({len(nonstat_df)/len(df)*100:.1f}%)")
    print(f"  Accuracy: {nonstat_df['is_correct'].mean()*100:.2f}%")
    print(f"  False Positives: {(nonstat_df['error_type'] == 'False Positive').sum()}")
    print(f"  False Negatives: {(nonstat_df['error_type'] == 'False Negative').sum()}")
    
    print("\n" + "="*60)
    print("=== ERROR PATTERNS BY SERIES CHARACTERISTICS ===")
    print("="*60)
    
    # Kurtosis buckets
    df['kurtosis_bucket'] = pd.cut(df['kurtosis'], bins=[-np.inf, 0, 3, 10, np.inf], 
                                    labels=['Platykurtic', 'Normal', 'Leptokurtic', 'Heavy Tails'])
    
    print("\n--- Accuracy by Kurtosis ---")
    for bucket in df['kurtosis_bucket'].unique():
        subset = df[df['kurtosis_bucket'] == bucket]
        if len(subset) > 0:
            print(f"  {bucket}: Accuracy {subset['is_correct'].mean()*100:.1f}% (n={len(subset)})")
    
    # Volatility buckets
    df['volatility_bucket'] = pd.qcut(df['cv'].fillna(0), q=4, labels=['Low', 'Medium-Low', 'Medium-High', 'High'])
    
    print("\n--- Accuracy by Volatility (CV) ---")
    for bucket in df['volatility_bucket'].unique():
        subset = df[df['volatility_bucket'] == bucket]
        if len(subset) > 0:
            print(f"  {bucket}: Accuracy {subset['is_correct'].mean()*100:.1f}% (n={len(subset)})")
    
    # Length buckets
    df['length_bucket'] = pd.cut(df['length'], bins=[0, 1000, 2000, 3000, 5000], 
                                  labels=['Short', 'Medium', 'Long', 'Very Long'])
    
    print("\n--- Accuracy by Series Length ---")
    for bucket in df['length_bucket'].unique():
        subset = df[df['length_bucket'] == bucket]
        if len(subset) > 0:
            print(f"  {bucket}: Accuracy {subset['is_correct'].mean()*100:.1f}% (n={len(subset)})")
    
    print("\n" + "="*60)
    print("=== RECOMMENDATIONS BASED ON LITERATURE ===")
    print("="*60)
    
    # Calculate problem areas
    fp_stationary = (stationary_df['error_type'] == 'False Positive').sum() / len(stationary_df) if len(stationary_df) > 0 else 0
    fn_nonstat = (nonstat_df['error_type'] == 'False Negative').sum() / len(nonstat_df) if len(nonstat_df) > 0 else 0
    
    print("\n--- Problem Areas ---")
    if fp_stationary > 0.3:
        print(f"• HIGH False Positives on Stationary ({fp_stationary:.1%})")
        print("  → Literature suggests: CUSUM is optimal for stationary mean-shift detection")
        print("  → Consider: Increase CUSUM weight in ensemble for stationary series")
    
    if fn_nonstat > 0.3:
        print(f"• HIGH False Negatives on Non-Stationary ({fn_nonstat:.1%})")
        print("  → Literature suggests: Bayesian Online CPD handles non-stationarity better")
        print("  → Consider: Use PELT algorithm or detrending before analysis")
    
    # Heavy tails problem
    heavy_tails = df[df['kurtosis_bucket'] == 'Heavy Tails']
    if len(heavy_tails) > 0 and heavy_tails['is_correct'].mean() < 0.6:
        print(f"• LOW accuracy on Heavy-Tailed series ({heavy_tails['is_correct'].mean()*100:.1f}%)")
        print("  → Literature suggests: Robust methods (e.g., Huber loss, median-based stats)")
        print("  → Consider: Add robust scale estimators (MAD instead of std)")
    
    print("\n--- Alternative Models to Consider ---")
    print("1. PELT Algorithm: For multiple change points in non-stationary data")
    print("2. Bayesian Online CPD: For real-time detection with uncertainty quantification")
    print("3. Robust Statistics: MAD, Huber M-estimators for heavy-tailed series")
    print("4. Regime-Switching Models: Hidden Markov Models for financial data")
    
    # --- Save Domain Characteristics ---
    print("\n--- Saving Domain Characteristics ---")
    
    # Summary stats
    domain_summary = {
        'total_series': len(df),
        'stationary_pct': len(stationary_df) / len(df) * 100,
        'avg_kurtosis': df['kurtosis'].mean(),
        'avg_autocorr': df['autocorr_lag1'].mean(),
        'avg_cv': df['cv'].mean(),
        'overall_accuracy': df['is_correct'].mean() * 100,
        'fp_rate': (df['error_type'] == 'False Positive').sum() / len(df) * 100,
        'fn_rate': (df['error_type'] == 'False Negative').sum() / len(df) * 100,
        'accuracy_by_stationarity': {
            'stationary': stationary_df['is_correct'].mean() * 100 if len(stationary_df) > 0 else None,
            'non_stationary': nonstat_df['is_correct'].mean() * 100 if len(nonstat_df) > 0 else None
        },
        'domain_classification': 'Financial/Economic' if df['kurtosis'].mean() > 3 else 'Other',
        'recommendations': []
    }
    
    # Add recommendations
    if fp_stationary > 0.3:
        domain_summary['recommendations'].append('Increase CUSUM weight for stationary series')
    if fn_nonstat > 0.3:
        domain_summary['recommendations'].append('Consider Bayesian Online CPD for non-stationary series')
    if len(heavy_tails) > 0 and heavy_tails['is_correct'].mean() < 0.6:
        domain_summary['recommendations'].append('Use robust statistics for heavy-tailed series')
    
    # Save to JSON
    json_path = os.path.join(base_dir, 'domain_characteristics.json')
    with open(json_path, 'w') as f:
        json.dump(domain_summary, f, indent=2)
    print(f"Saved domain summary to: {json_path}")
    
    # Save detailed DataFrame
    csv_path = os.path.join(base_dir, 'series_characteristics.csv')
    df.to_csv(csv_path, index=False)
    print(f"Saved detailed characteristics to: {csv_path}")
    
    # --- Visualization ---
    print("\nGenerating visualizations...")
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Accuracy by Stationarity
    ax1 = axes[0, 0]
    stationarity_accuracy = df.groupby('is_stationary')['is_correct'].mean() * 100
    stationarity_accuracy.plot(kind='bar', ax=ax1, color=['red', 'green'])
    ax1.set_title('Accuracy by Stationarity')
    ax1.set_xlabel('Is Stationary')
    ax1.set_ylabel('Accuracy (%)')
    ax1.set_xticklabels(['Non-Stationary', 'Stationary'], rotation=0)
    
    # 2. Error Types Distribution
    ax2 = axes[0, 1]
    error_counts = df['error_type'].value_counts()
    error_counts.plot(kind='pie', ax=ax2, autopct='%1.1f%%', colors=['green', 'orange', 'red'])
    ax2.set_title('Prediction Outcomes')
    ax2.set_ylabel('')
    
    # 3. Kurtosis vs Accuracy
    ax3 = axes[1, 0]
    kurtosis_accuracy = df.groupby('kurtosis_bucket')['is_correct'].mean() * 100
    kurtosis_accuracy.plot(kind='bar', ax=ax3, color='steelblue')
    ax3.set_title('Accuracy by Kurtosis')
    ax3.set_xlabel('Kurtosis Bucket')
    ax3.set_ylabel('Accuracy (%)')
    ax3.tick_params(axis='x', rotation=45)
    
    # 4. Prediction Probability Distribution by Error Type
    ax4 = axes[1, 1]
    for error_type in df['error_type'].unique():
        subset = df[df['error_type'] == error_type]
        ax4.hist(subset['pred_prob'], bins=30, alpha=0.5, label=error_type)
    ax4.set_title('Prediction Probability by Error Type')
    ax4.set_xlabel('Predicted Probability')
    ax4.set_ylabel('Count')
    ax4.legend()
    
    plt.tight_layout()
    fig_path = os.path.join(base_dir, 'deep_error_analysis.png')
    plt.savefig(fig_path, dpi=150)
    print(f"Visualization saved to: {fig_path}")
    
    plt.close()
    
    print("\n=== Analysis Complete ===")

if __name__ == "__main__":
    deep_error_analysis()
