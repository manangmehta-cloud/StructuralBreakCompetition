"""
Compare model predictions by cluster to find where each model type excels.
Clusters based on: volatility regime, CV, tail behavior, etc.
"""
import os
import sys
import numpy as np
import pandas as pd
import joblib
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(base_dir, 'submission'))

from features import extract_features_with_contagion


def analyze_model_clusters():
    print("=== Model Performance by Cluster Analysis ===\n")
    
    # Load data
    data_dir = os.path.join(base_dir, "data")
    X_train = pd.read_parquet(os.path.join(data_dir, "X_train.parquet"), engine='fastparquet')
    y_train = pd.read_parquet(os.path.join(data_dir, "y_train.parquet"), engine='fastparquet')
    
    print("Extracting features...")
    features = extract_features_with_contagion(X_train)
    
    # Align
    common_ids = features.index.intersection(y_train.index)
    X_feat = features.loc[common_ids].fillna(0).replace([np.inf, -np.inf], 0)
    y = y_train.loc[common_ids, 'structural_breakpoint'].astype(int)
    
    print(f"Dataset: {len(common_ids)} samples\n")
    
    # =========================================
    # 1. Define cluster criteria
    # =========================================
    print("Creating clusters based on data characteristics...")
    
    # Cluster 1: Volatility regime (based on global_cv)
    cv_median = X_feat['global_cv'].median()
    high_vol = X_feat['global_cv'] > cv_median
    
    # Cluster 2: Tail behavior (based on kurtosis)
    kurt_median = X_feat['kurtosis_diff'].abs().median()
    heavy_tails = X_feat['kurtosis_diff'].abs() > kurt_median
    
    # Cluster 3: Distributional distance (based on wasserstein)
    wass_median = X_feat['wasserstein'].median()
    high_dist = X_feat['wasserstein'] > wass_median
    
    # Cluster 4: Structural change intensity (based on chow_stat)
    chow_median = X_feat['chow_stat'].median()
    strong_break = X_feat['chow_stat'] > chow_median
    
    # Cluster 5: K-Means clustering on key features
    cluster_features = ['global_cv', 'wasserstein', 'ks_stat', 'kurtosis_diff', 'hurst_diff', 'mad_diff']
    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    kmeans_labels = kmeans.fit_predict(X_feat[cluster_features].fillna(0))
    
    clusters = {
        'Low Volatility': ~high_vol,
        'High Volatility': high_vol,
        'Light Tails': ~heavy_tails,
        'Heavy Tails': heavy_tails,
        'Low Distributional Distance': ~high_dist,
        'High Distributional Distance': high_dist,
        'Weak Structural Break': ~strong_break,
        'Strong Structural Break': strong_break,
    }
    
    # Add K-Means clusters
    for i in range(5):
        clusters[f'KMeans Cluster {i}'] = kmeans_labels == i
    
    # =========================================
    # 2. Load OOF predictions from each model
    # =========================================
    print("\nLoading OOF predictions...")
    model_dir = os.path.join(base_dir, "submission")
    
    predictions = {}
    
    # ElasticNet (if available)
    elasticnet_path = os.path.join(model_dir, "elasticnet_models.joblib")
    if os.path.exists(elasticnet_path):
        # We need to compute OOF predictions
        from sklearn.model_selection import StratifiedKFold
        from sklearn.preprocessing import StandardScaler
        
        scaler = joblib.load(os.path.join(model_dir, "elasticnet_scaler.joblib"))
        models = joblib.load(elasticnet_path)
        
        X_scaled = scaler.transform(X_feat)
        kf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
        oof_preds = np.zeros(len(X_feat))
        
        for fold, (_, val_idx) in enumerate(kf.split(X_feat, y)):
            oof_preds[val_idx] = models[fold].predict_proba(X_scaled[val_idx])[:, 1]
        
        predictions['ElasticNet'] = oof_preds
        print(f"  ElasticNet: loaded")
    
    # GBDT OOF (load from saved file or recompute)
    lgb_path = os.path.join(model_dir, "lgb_models.joblib")
    xgb_path = os.path.join(model_dir, "xgb_models.joblib")
    cb_path = os.path.join(model_dir, "cb_models.joblib")
    
    if os.path.exists(lgb_path) and os.path.exists(xgb_path) and os.path.exists(cb_path):
        from sklearn.model_selection import StratifiedKFold
        
        lgb_models = joblib.load(lgb_path)
        xgb_models = joblib.load(xgb_path)
        cb_models = joblib.load(cb_path)
        
        kf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
        
        lgb_oof = np.zeros(len(X_feat))
        xgb_oof = np.zeros(len(X_feat))
        cb_oof = np.zeros(len(X_feat))
        
        for fold, (_, val_idx) in enumerate(kf.split(X_feat, y)):
            lgb_oof[val_idx] = lgb_models[fold].predict_proba(X_feat.iloc[val_idx])[:, 1]
            xgb_oof[val_idx] = xgb_models[fold].predict_proba(X_feat.iloc[val_idx])[:, 1]
            cb_oof[val_idx] = cb_models[fold].predict_proba(X_feat.iloc[val_idx])[:, 1]
        
        predictions['LightGBM'] = lgb_oof
        predictions['XGBoost'] = xgb_oof
        predictions['CatBoost'] = cb_oof
        predictions['GBDT_Ensemble'] = (lgb_oof + xgb_oof + cb_oof) / 3
        print(f"  GBDT models: loaded (LGB, XGB, CB)")
    
    # Econometric scores (from features)
    econ_cols = ['ks_stat', 'wasserstein', 'mannwhitney_score', 'levene_score', 'chow_stat']
    if all(c in X_feat.columns for c in econ_cols):
        # Simple weighted average of econometric scores
        econ_weights = {'ks_stat': 0.25, 'wasserstein': 0.20, 'mannwhitney_score': 0.20, 
                       'levene_score': 0.15, 'chow_stat': 0.20}
        econ_score = sum(X_feat[c].clip(0, 1) * w for c, w in econ_weights.items())
        predictions['Econometric'] = econ_score.values
        print(f"  Econometric: computed")
    
    # =========================================
    # 3. Analyze performance by cluster
    # =========================================
    print("\n" + "="*70)
    print("MODEL PERFORMANCE BY CLUSTER")
    print("="*70)
    
    results = []
    
    for cluster_name, mask in clusters.items():
        mask = mask.values if hasattr(mask, 'values') else mask
        n_samples = mask.sum()
        base_rate = y.iloc[mask].mean() if hasattr(y, 'iloc') else y[mask].mean()
        
        row = {'Cluster': cluster_name, 'N': n_samples, 'BaseRate': f"{base_rate:.2%}"}
        
        for model_name, preds in predictions.items():
            try:
                auc = roc_auc_score(y.iloc[mask] if hasattr(y, 'iloc') else y[mask], preds[mask])
                row[model_name] = auc
            except:
                row[model_name] = np.nan
        
        results.append(row)
    
    df_results = pd.DataFrame(results)
    
    # Pretty print
    model_cols = [c for c in df_results.columns if c not in ['Cluster', 'N', 'BaseRate']]
    
    print(f"\n{'Cluster':<30} {'N':>6} {'Base':>6} ", end='')
    for m in model_cols:
        print(f"{m[:8]:>9}", end='')
    print()
    print("-" * (45 + 9 * len(model_cols)))
    
    for _, row in df_results.iterrows():
        print(f"{row['Cluster']:<30} {row['N']:>6} {row['BaseRate']:>6} ", end='')
        for m in model_cols:
            val = row[m]
            if pd.notna(val):
                # Highlight best performer
                print(f"{val:>9.4f}", end='')
            else:
                print(f"{'N/A':>9}", end='')
        print()
    
    # =========================================
    # 4. Find best model per cluster
    # =========================================
    print("\n" + "="*70)
    print("BEST MODEL PER CLUSTER")
    print("="*70)
    
    for _, row in df_results.iterrows():
        aucs = {m: row[m] for m in model_cols if pd.notna(row[m])}
        if aucs:
            best_model = max(aucs, key=aucs.get)
            best_auc = aucs[best_model]
            print(f"{row['Cluster']:<30} -> {best_model:<15} (AUC: {best_auc:.4f})")
    
    # =========================================
    # 5. Save results
    # =========================================
    results_path = os.path.join(base_dir, "visualizations", "model_cluster_comparison.csv")
    df_results.to_csv(results_path, index=False)
    print(f"\nResults saved to: {results_path}")
    
    return df_results


if __name__ == "__main__":
    analyze_model_clusters()
