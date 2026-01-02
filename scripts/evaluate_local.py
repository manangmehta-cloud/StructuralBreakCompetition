"""
Local Training and Evaluation Script

Trains all models and reports Train AUC and Test AUC separately.
Usage: python evaluate_local.py [--gbdt-only]
"""
import os
import sys
import argparse
import pandas as pd
import numpy as np
import joblib
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import xgboost as xgb

# Optional GBDT imports
try:
    import lightgbm as lgb
    import catboost as cb
    HAS_EXTRA_GBDT = True
except ImportError:
    HAS_EXTRA_GBDT = False

# Add submission dir to path
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(base_dir, 'submission'))

from features import extract_features_with_contagion as extract_features
from train_dl import TimeSeriesPairDataset, SiameseGRU

def evaluate_local(gbdt_only=False):
    print("=== Local Training & Evaluation ===\n")
    
    data_dir = os.path.join(base_dir, "data")
    X_path = os.path.join(data_dir, "X_train.parquet")
    y_path = os.path.join(data_dir, "y_train.parquet")
    
    print("Loading data...")
    X_train_full = pd.read_parquet(X_path, engine='fastparquet', index=False)
    y_train_full = pd.read_parquet(y_path, engine='fastparquet')
    
    print("Extracting features...")
    features = extract_features(X_train_full)
    
    # Align
    common_ids = features.index.intersection(y_train_full.index)
    X_feat = features.loc[common_ids].fillna(0)
    y_target = y_train_full.loc[common_ids, "structural_breakpoint"].astype(int)
    
    # Train/Test Split (80/20)
    print("\nSplitting data (80% train, 20% test)...")
    train_ids, test_ids = train_test_split(common_ids, test_size=0.2, random_state=42, stratify=y_target)
    
    X_train = X_feat.loc[train_ids]
    X_test = X_feat.loc[test_ids]
    y_train = y_target.loc[train_ids]
    y_test = y_target.loc[test_ids]
    
    print(f"Train size: {len(train_ids)}, Test size: {len(test_ids)}")
    
    # Preprocessing
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    pca = PCA(n_components=5)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)
    
    X_train_final = np.hstack([X_train_scaled, X_train_pca])
    X_test_final = np.hstack([X_test_scaled, X_test_pca])
    
    # ===== 1. XGBoost with Regularization =====
    print("\n--- Training XGBoost (Regularized) ---")
    
    # Further split train for early stopping
    X_tr, X_es, y_tr, y_es = train_test_split(X_train_final, y_train, test_size=0.15, random_state=42, stratify=y_train)
    
    xgb_model = xgb.XGBClassifier(
        n_estimators=500, 
        max_depth=3,              # Reduced
        learning_rate=0.05,
        subsample=0.6,            # Reduced
        colsample_bytree=0.6,     # Reduced
        reg_lambda=1.0,           # L2
        reg_alpha=0.1,            # L1
        min_child_weight=5,
        eval_metric='auc', 
        early_stopping_rounds=50,
        n_jobs=-1
    )
    xgb_model.fit(X_tr, y_tr, eval_set=[(X_es, y_es)], verbose=False)
    print(f"XGBoost stopped at iteration {xgb_model.best_iteration}")
    
    xgb_train_preds = xgb_model.predict_proba(X_train_final)[:, 1]
    xgb_test_preds = xgb_model.predict_proba(X_test_final)[:, 1]
    
    xgb_train_auc = roc_auc_score(y_train, xgb_train_preds)
    xgb_test_auc = roc_auc_score(y_test, xgb_test_preds)
    
    print(f"XGBoost Train AUC: {xgb_train_auc:.4f}")
    print(f"XGBoost Test AUC:  {xgb_test_auc:.4f}")
    
    # ===== 2. Robust Statistics (MAD, Huber) =====
    print("\n--- Robust Statistics Baseline ---")
    
    # MAD diff as robust volatility measure
    if 'mad_diff' in X_test.columns:
        mad_test = X_test['mad_diff'].fillna(0).values
        # Normalize for AUC (higher mad_diff = more likely break)
        mad_normalized = (mad_test - mad_test.min()) / (mad_test.max() - mad_test.min() + 1e-8)
        mad_test_auc = roc_auc_score(y_test, mad_normalized)
        print(f"MAD Diff Test AUC: {mad_test_auc:.4f}")
    
    # Huber diff as robust location measure
    if 'huber_diff' in X_test.columns:
        huber_test = np.abs(X_test['huber_diff'].fillna(0).values)
        huber_normalized = (huber_test - huber_test.min()) / (huber_test.max() - huber_test.min() + 1e-8)
        huber_test_auc = roc_auc_score(y_test, huber_normalized)
        print(f"Huber Diff Test AUC: {huber_test_auc:.4f}")
    
    # ===== 2b. All Econometric/Robust Scores =====
    print("\n--- Individual Econometric/Robust Score AUCs (Test Set) ---")
    # Removed ttest_score (unreliable for heavy-tailed data), added mad_diff, huber_diff
    econometric_cols = ['mannwhitney_score', 'levene_score', 'ansari_score', 'mood_score', 'ks_stat', 'wasserstein', 'mad_diff', 'huber_diff']
    
    econ_results = {}
    for col in econometric_cols:
        if col in X_test.columns:
            try:
                score = roc_auc_score(y_test, X_test[col].fillna(0.5))
                econ_results[col] = score
                print(f"  {col:<20}: {score:.4f}")
            except:
                print(f"  {col:<20}: ERROR")
    
    
    # ===== 3. Siamese GRU (Skip if gbdt_only) =====
    if gbdt_only:
        print("\n--- Skipping Siamese GRU (--gbdt-only mode) ---")
        dl_train_auc = 0.5
        dl_test_auc = 0.5
        dl_test_preds = np.full(len(y_test), 0.5)
    else:
        print("\n--- Training Siamese GRU ---")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Device: {device}")
        
        # Build datasets
        X_train_raw = X_train_full[X_train_full['id'].isin(train_ids)] if 'id' in X_train_full.columns else X_train_full.loc[train_ids]
        X_test_raw = X_train_full[X_train_full['id'].isin(test_ids)] if 'id' in X_train_full.columns else X_train_full.loc[test_ids]
        
        ds_train = TimeSeriesPairDataset(X_train_raw, y_train_full.loc[train_ids], max_len=100)
        ds_test = TimeSeriesPairDataset(X_test_raw, y_train_full.loc[test_ids], max_len=100)
        
        loader_train = DataLoader(ds_train, batch_size=64, shuffle=True)
        loader_test = DataLoader(ds_test, batch_size=256, shuffle=False)
        
        model = SiameseGRU().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        bce_criterion = nn.BCELoss()
        
        def auc_loss(preds, targets):
            bce = bce_criterion(preds, targets)
            pos_mask = (targets == 1)
            neg_mask = (targets == 0)
            if pos_mask.sum() > 0 and neg_mask.sum() > 0:
                pos_preds = preds[pos_mask]
                neg_preds = preds[neg_mask]
                n_pairs = min(len(pos_preds), len(neg_preds), 32)
                pairwise = torch.sigmoid(neg_preds[:n_pairs].unsqueeze(1) - pos_preds[:n_pairs].unsqueeze(0) + 0.1)
                return bce + 0.5 * pairwise.mean()
            return bce
        
        model.train()
        for epoch in range(10):
            for x0, x1, y_batch in loader_train:
                if len(y_batch) < 2:
                    continue
                x0, x1, y_batch = x0.to(device), x1.to(device), y_batch.to(device)
                optimizer.zero_grad()
                out = model(x0, x1)
                if out.dim() == 0:
                    out = out.unsqueeze(0)
                loss = auc_loss(out, y_batch)
                loss.backward()
                optimizer.step()
        
        # Evaluate DL
        model.eval()
        
        def get_dl_preds(loader, ds):
            preds = []
            with torch.no_grad():
                for batch in loader:
                    x0, x1 = batch[0].to(device), batch[1].to(device)
                    out = model(x0, x1)
                    if out.dim() == 0:
                        out = out.unsqueeze(0)
                    preds.append(out.cpu().numpy())
            return np.concatenate(preds) if preds else np.array([0.5])
        
        dl_train_preds = get_dl_preds(loader_train, ds_train)
        dl_test_preds = get_dl_preds(loader_test, ds_test)
        
        # Need to align with original y values
        dl_train_auc = roc_auc_score(ds_train.y.numpy(), dl_train_preds)
        dl_test_auc = roc_auc_score(ds_test.y.numpy(), dl_test_preds)
        
        print(f"Siamese GRU Train AUC: {dl_train_auc:.4f}")
        print(f"Siamese GRU Test AUC:  {dl_test_auc:.4f}")
    
    # ===== ENSEMBLE =====
    print("\n" + "="*50)
    if gbdt_only:
        print("=== GBDT-ONLY RESULTS ===")
        print("="*50)
        print(f"\nXGBoost Test AUC: {xgb_test_auc:.4f}")
        print("\n--- Summary ---")
        print(f"{'Model':<20} {'Train AUC':<12} {'Test AUC':<12}")
        print("-" * 44)
        print(f"{'XGBoost':<20} {xgb_train_auc:.4f}       {xgb_test_auc:.4f}")
    else:
        print("=== ENSEMBLE RESULTS ===")
        print("="*50)
        
        # Use robust econometric composite instead of ttest
        econ_cols = ['mannwhitney_score', 'levene_score', 'ansari_score', 'mood_score', 'ks_stat', 'wasserstein', 'mad_diff', 'huber_diff']
        econ_composite = X_test[[c for c in econ_cols if c in X_test.columns]].fillna(0.5).mean(axis=1).values
        
        # Align predictions to test IDs (weights from learned ensemble)
        ensemble_test = 0.34 * xgb_test_preds + 0.35 * dl_test_preds[:len(xgb_test_preds)] + 0.31 * econ_composite
        ensemble_test_auc = roc_auc_score(y_test, ensemble_test)
        
        print(f"\nEnsemble Test AUC: {ensemble_test_auc:.4f}")
        
        print("\n--- Summary ---")
        print(f"{'Model':<20} {'Train AUC':<12} {'Test AUC':<12}")
        print("-" * 44)
        print(f"{'XGBoost':<20} {xgb_train_auc:.4f}       {xgb_test_auc:.4f}")
        print(f"{'Siamese GRU':<20} {dl_train_auc:.4f}       {dl_test_auc:.4f}")
        print(f"{'Econ Composite':<20} {'N/A':<12} {roc_auc_score(y_test, econ_composite):.4f}")
        print(f"{'Ensemble':<20} {'N/A':<12} {ensemble_test_auc:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Local Training and Evaluation")
    parser.add_argument("--gbdt-only", action="store_true", help="Skip GRU training (GBDT ensemble only)")
    args = parser.parse_args()
    evaluate_local(gbdt_only=args.gbdt_only)
