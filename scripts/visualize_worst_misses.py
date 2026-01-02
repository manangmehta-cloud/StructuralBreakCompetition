"""
Visualize Worst Prediction Misses

Creates plots of the 30 worst prediction errors:
- False Positives: Non-breaks predicted as breaks (high pred, y=0)
- False Negatives: Breaks predicted as non-breaks (low pred, y=1)

Each plot shows the pre/post time series with prediction and actual label.
"""
import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
import xgboost as xgb
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Add submission dir to path
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(base_dir, 'submission'))

from features import extract_features_with_contagion as extract_features

def visualize_worst_misses(n_worst=30):
    print("=== Visualizing Worst Prediction Misses ===\n")
    
    data_dir = os.path.join(base_dir, "data")
    output_dir = os.path.join(base_dir, "visualizations", "worst_misses")
    os.makedirs(output_dir, exist_ok=True)
    
    # Load data
    print("Loading data...")
    X_raw = pd.read_parquet(os.path.join(data_dir, "X_train.parquet"), engine='fastparquet', index=False)
    y_train = pd.read_parquet(os.path.join(data_dir, "y_train.parquet"), engine='fastparquet')
    
    # Extract features
    print("Extracting features...")
    features = extract_features(X_raw)
    
    # Align
    common_ids = features.index.intersection(y_train.index)
    X_feat = features.loc[common_ids].fillna(0)
    y_target = y_train.loc[common_ids, "structural_breakpoint"].astype(int)
    
    # Quick train/test split
    from sklearn.model_selection import train_test_split
    train_ids, test_ids = train_test_split(common_ids, test_size=0.2, random_state=42, stratify=y_target)
    
    X_train = X_feat.loc[train_ids]
    X_test = X_feat.loc[test_ids]
    y_train_split = y_target.loc[train_ids]
    y_test = y_target.loc[test_ids]
    
    # Train a simple model
    print("Training XGBoost for error analysis...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model = xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, n_jobs=-1, verbosity=0)
    model.fit(X_train_scaled, y_train_split)
    
    preds = model.predict_proba(X_test_scaled)[:, 1]
    auc = roc_auc_score(y_test, preds)
    print(f"Test AUC: {auc:.4f}")
    
    # Calculate errors
    errors = pd.DataFrame({
        'id': test_ids,
        'y_true': y_test.values,
        'y_pred': preds,
        'error': np.abs(y_test.values - preds),
        'error_type': np.where((y_test.values == 0) & (preds > 0.5), 'FP',
                              np.where((y_test.values == 1) & (preds < 0.5), 'FN', 'OK'))
    })
    
    # Get worst misses
    worst = errors.nlargest(n_worst, 'error')
    
    print(f"\n=== Top {n_worst} Worst Misses ===")
    print(f"False Positives (predicted break, actually no break): {(worst['error_type'] == 'FP').sum()}")
    print(f"False Negatives (predicted no break, actually break): {(worst['error_type'] == 'FN').sum()}")
    
    # Plot each worst miss
    print(f"\nGenerating plots in {output_dir}...")
    
    # Group raw data by ID for faster lookup
    if 'id' in X_raw.columns:
        id_groups = X_raw.groupby('id')
    else:
        id_groups = X_raw.groupby(level='id')
    
    for rank, (idx, row) in enumerate(worst.iterrows()):
        series_id = row['id']
        y_true = int(row['y_true'])
        y_pred = row['y_pred']
        error_type = row['error_type']
        
        try:
            group = id_groups.get_group(series_id)
            v0 = group.loc[group['period'] == 0, 'value'].values
            v1 = group.loc[group['period'] == 1, 'value'].values
            
            # Create plot
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            # Pre-break period
            axes[0].plot(v0, 'b-', linewidth=0.8)
            axes[0].set_title(f'Pre-Break Period (n={len(v0)})')
            axes[0].set_xlabel('Time')
            axes[0].set_ylabel('Value')
            axes[0].axhline(y=np.mean(v0), color='r', linestyle='--', alpha=0.5, label=f'Mean: {np.mean(v0):.2f}')
            axes[0].legend()
            
            # Post-break period
            axes[1].plot(v1, 'g-', linewidth=0.8)
            axes[1].set_title(f'Post-Break Period (n={len(v1)})')
            axes[1].set_xlabel('Time')
            axes[1].set_ylabel('Value')
            axes[1].axhline(y=np.mean(v1), color='r', linestyle='--', alpha=0.5, label=f'Mean: {np.mean(v1):.2f}')
            axes[1].legend()
            
            # Stats
            mean_diff = np.mean(v1) - np.mean(v0)
            std_diff = np.std(v1) - np.std(v0)
            
            # Title with prediction info
            title_color = 'red' if error_type == 'FP' else 'orange'
            fig.suptitle(
                f'Rank #{rank+1} | ID: {series_id} | {error_type}\n'
                f'Actual: {"BREAK" if y_true == 1 else "NO BREAK"} | Predicted: {y_pred:.3f}\n'
                f'Mean diff: {mean_diff:.3f} | Std diff: {std_diff:.3f}',
                fontsize=12, color=title_color
            )
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, f'{rank+1:02d}_{error_type}_{series_id}.png'), dpi=100)
            plt.close()
            
            # Print summary
            print(f"  {rank+1:2d}. {error_type} | ID={series_id} | Pred={y_pred:.3f} | Actual={y_true} | MeanDiff={mean_diff:.3f}")
            
        except Exception as e:
            print(f"  Error plotting {series_id}: {e}")
    
    print(f"\n✅ Saved {n_worst} plots to {output_dir}")
    
    # Also save a summary CSV
    summary_path = os.path.join(output_dir, "worst_misses_summary.csv")
    
    # Add features to worst misses
    worst_features = X_feat.loc[worst['id'].values]
    worst_with_features = worst.set_index('id').join(worst_features)
    worst_with_features.to_csv(summary_path)
    print(f"✅ Saved feature summary to {summary_path}")
    
    # ========================================
    # CLUSTER-BASED CONFUSION MATRIX ANALYSIS
    # ========================================
    print("\n" + "="*60)
    print("CLUSTER-BASED CONFUSION MATRIX ANALYSIS")
    print("="*60)
    
    from sklearn.cluster import KMeans
    from sklearn.metrics import confusion_matrix, classification_report
    
    # Compute series characteristics for ALL test series
    print("\nComputing series characteristics for clustering...")
    
    def calc_series_stats(group):
        vals = group['value'].values
        if len(vals) < 10:
            return pd.Series({'vol': np.nan, 'kurt': np.nan, 'acf1': np.nan, 'trend': np.nan})
        
        vol = np.std(vals)
        kurt = pd.Series(vals).kurtosis()
        acf1 = np.corrcoef(vals[:-1], vals[1:])[0, 1] if np.std(vals[:-1]) > 0 and np.std(vals[1:]) > 0 else 0
        trend = np.polyfit(range(len(vals)), vals, 1)[0] if len(vals) > 1 else 0
        
        return pd.Series({'vol': vol, 'kurt': kurt, 'acf1': acf1, 'trend': trend})
    
    chars = id_groups.apply(calc_series_stats).fillna(0)
    
    # Cluster into 4 types
    n_clusters = 4
    chars_scaled = StandardScaler().fit_transform(chars)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    chars['cluster'] = kmeans.fit_predict(chars_scaled)
    
    # Name clusters based on characteristics
    cluster_names = {}
    cluster_stats = chars.groupby('cluster').mean()
    for c in range(n_clusters):
        stats = cluster_stats.loc[c]
        if stats['vol'] > cluster_stats['vol'].median() and stats['kurt'] > cluster_stats['kurt'].median():
            cluster_names[c] = "High-Vol/Fat-Tail"
        elif stats['vol'] > cluster_stats['vol'].median():
            cluster_names[c] = "High-Volatility"
        elif stats['acf1'] > cluster_stats['acf1'].median():
            cluster_names[c] = "High-Persistence"
        else:
            cluster_names[c] = "Low-Vol/Stable"
    
    chars['cluster_name'] = chars['cluster'].map(cluster_names)
    
    print(f"\nCluster Distribution:")
    print(chars['cluster_name'].value_counts())
    
    # Get cluster assignments for test set
    test_clusters = chars.loc[test_ids, 'cluster_name'].values
    
    # Binary predictions at 0.5 threshold
    y_pred_binary = (preds > 0.5).astype(int)
    
    # Overall confusion matrix
    print("\n--- OVERALL CONFUSION MATRIX ---")
    cm_overall = confusion_matrix(y_test, y_pred_binary)
    print(f"                  Predicted")
    print(f"                  No Break  Break")
    print(f"Actual No Break   {cm_overall[0,0]:7d}  {cm_overall[0,1]:5d}")
    print(f"Actual Break      {cm_overall[1,0]:7d}  {cm_overall[1,1]:5d}")
    
    # Per-cluster confusion matrices
    print("\n--- CONFUSION MATRIX BY CLUSTER TYPE ---")
    
    cluster_results = {}
    for cluster_name in sorted(chars['cluster_name'].unique()):
        mask = test_clusters == cluster_name
        if mask.sum() < 10:
            continue
            
        y_true_cluster = y_test.values[mask]
        y_pred_cluster = y_pred_binary[mask]
        preds_cluster = preds[mask]
        
        cm = confusion_matrix(y_true_cluster, y_pred_cluster)
        auc_cluster = roc_auc_score(y_true_cluster, preds_cluster) if len(np.unique(y_true_cluster)) > 1 else 0.5
        
        # Calculate metrics
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        break_rate = y_true_cluster.mean() * 100
        
        cluster_results[cluster_name] = {
            'n': mask.sum(),
            'break_rate': break_rate,
            'auc': auc_cluster,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'fp': fp,
            'fn': fn
        }
        
        print(f"\n{cluster_name} (n={mask.sum()}, break_rate={break_rate:.1f}%)")
        print(f"  AUC: {auc_cluster:.4f} | Precision: {precision:.3f} | Recall: {recall:.3f} | F1: {f1:.3f}")
        print(f"  FP: {fp} | FN: {fn}")
    
    # Save cluster analysis
    cluster_df = pd.DataFrame(cluster_results).T
    cluster_path = os.path.join(output_dir, "cluster_confusion_analysis.csv")
    cluster_df.to_csv(cluster_path)
    print(f"\n✅ Saved cluster analysis to {cluster_path}")
    
    return worst, cluster_results

if __name__ == "__main__":
    visualize_worst_misses(n_worst=30)
