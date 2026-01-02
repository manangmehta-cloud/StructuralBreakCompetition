"""
Learn Optimal Ensemble Weights via Stacking

This script generates Out-of-Fold (OOF) predictions from each base model
and trains a Logistic Regression meta-model to learn the optimal blend weights.
"""
import os
import sys
import pandas as pd
import numpy as np
import joblib
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
import xgboost as xgb

# Add submission dir to path
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(base_dir, 'submission'))

from features import extract_features_with_contagion as extract_features
from train_dl import TimeSeriesPairDataset, SiameseGRU

def learn_weights():
    print("=== Learning Optimal Ensemble Weights ===\n")
    
    data_dir = os.path.join(base_dir, "data")
    X_path = os.path.join(data_dir, "X_train.parquet")
    y_path = os.path.join(data_dir, "y_train.parquet")
    
    print("Loading data...")
    X_train = pd.read_parquet(X_path, engine='fastparquet', index=False)
    y_train = pd.read_parquet(y_path, engine='fastparquet')
    
    # Extract features once
    print("Extracting features...")
    features = extract_features(X_train)
    
    # Align
    common_ids = features.index.intersection(y_train.index)
    X_feat = features.loc[common_ids].fillna(0)
    y_target = y_train.loc[common_ids, "structural_breakpoint"].astype(int)
    
    # Scaling + PCA
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_feat)
    
    pca = PCA(n_components=5)
    X_pca = pca.fit_transform(X_scaled)
    X_final = np.hstack([X_scaled, X_pca])
    
    # Get ALL econometric/robust scores directly (no OOF needed, they're unsupervised)
    # Removed ttest_score (unreliable for heavy-tailed data)
    # Added MAD and Huber for robustness
    econ_cols = ['mannwhitney_score', 'levene_score', 'ansari_score', 'mood_score', 'ks_stat', 'wasserstein', 'mad_diff', 'huber_diff']
    econ_scores = X_feat[econ_cols].fillna(0.5).values
    econ_composite = X_feat[econ_cols].fillna(0.5).mean(axis=1).values
    
    # Initialize OOF arrays
    n_samples = len(common_ids)
    oof_xgb = np.zeros(n_samples)
    oof_dl = np.zeros(n_samples)
    
    # K-Fold for OOF predictions
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    print("\nGenerating OOF predictions (5-Fold)...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X_final, y_target)):
        print(f"\n--- Fold {fold+1}/5 ---")
        
        X_tr, X_val = X_final[train_idx], X_final[val_idx]
        y_tr, y_val = y_target.iloc[train_idx], y_target.iloc[val_idx]
        
        # XGBoost OOF
        # XGBoost with robust configuration for heavy-tailed data
        xgb_model = xgb.XGBClassifier(
            n_estimators=100, max_depth=4, learning_rate=0.1,
            reg_alpha=0.5, reg_lambda=2.0, min_child_weight=10,
            subsample=0.7, colsample_bytree=0.7, n_jobs=-1
        )
        xgb_model.fit(X_tr, y_tr)
        oof_xgb[val_idx] = xgb_model.predict_proba(X_val)[:, 1]
        
        # Siamese GRU OOF (requires rebuilding dataset for fold)
        # This is expensive, so we use a simplified approach
        # Train on train_idx IDs, predict on val_idx IDs
        train_ids = common_ids[train_idx]
        val_ids = common_ids[val_idx]
        
        y_train_fold = y_train.loc[train_ids]
        
        # Build dataset - y_train_fold is already a DataFrame slice
        ds_train = TimeSeriesPairDataset(
            X_train[X_train['id'].isin(train_ids)] if 'id' in X_train.columns else X_train.loc[train_ids],
            y_train_fold,
            max_len=100
        )
        loader_train = DataLoader(ds_train, batch_size=64, shuffle=True)
        
        # Train DL with AUC-aware loss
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
                pos_sample = pos_preds[:n_pairs]
                neg_sample = neg_preds[:n_pairs]
                pairwise = torch.sigmoid(neg_sample.unsqueeze(1) - pos_sample.unsqueeze(0) + 0.1)
                ranking_loss = pairwise.mean()
            else:
                ranking_loss = 0
            return bce + 0.5 * ranking_loss
        
        model.train()
        for epoch in range(5):  # Quick training for OOF
            for x0, x1, y in loader_train:
                if len(y) < 2:
                    continue
                x0, x1, y = x0.to(device), x1.to(device), y.to(device)
                optimizer.zero_grad()
                out = model(x0, x1)
                if out.dim() == 0:
                    out = out.unsqueeze(0)
                loss = auc_loss(out, y)
                loss.backward()
                optimizer.step()
        
        # Predict on val
        model.eval()
        ds_val = TimeSeriesPairDataset(
            X_train[X_train['id'].isin(val_ids)] if 'id' in X_train.columns else X_train.loc[val_ids],
            y_train.loc[val_ids],  # Already a DataFrame
            max_len=100
        )
        loader_val = DataLoader(ds_val, batch_size=256, shuffle=False)
        
        dl_preds = []
        with torch.no_grad():
            for x0, x1, y in loader_val:
                x0, x1 = x0.to(device), x1.to(device)
                out = model(x0, x1)
                dl_preds.append(out.cpu().numpy())
        
        if dl_preds:
            dl_preds_flat = np.concatenate(dl_preds)
            # Map back to val_idx
            for i, vid in enumerate(ds_val.ids):
                idx_in_val = np.where(val_ids == vid)[0]
                if len(idx_in_val) > 0:
                    oof_dl[val_idx[idx_in_val[0]]] = dl_preds_flat[i]
    
    print("\n--- OOF Predictions Complete ---")
    
    print(f"\nIndividual Model AUCs:")
    print(f"  XGBoost:         {roc_auc_score(y_target, oof_xgb):.4f}")
    print(f"  Siamese GRU:     {roc_auc_score(y_target, oof_dl):.4f}")
    print(f"  Econ Composite:  {roc_auc_score(y_target, econ_composite):.4f}")
    for i, col in enumerate(econ_cols):
        print(f"    {col}: {roc_auc_score(y_target, econ_scores[:, i]):.4f}")
    
    # Stack OOF predictions: XGBoost, DL, and all 7 econometric scores
    X_stack = np.column_stack([oof_xgb, oof_dl, econ_scores])
    
    # Train meta-model (Logistic Regression)
    print("\nTraining Meta-Model (Logistic Regression on 9 features)...")
    meta_model = LogisticRegression(max_iter=1000)
    meta_model.fit(X_stack, y_target)
    
    # Extract weights (coefficients indicate relative importance)
    raw_weights = meta_model.coef_[0]
    # Normalize to sum to 1
    weights = np.abs(raw_weights) / np.abs(raw_weights).sum()
    
    feature_names = ['XGBoost', 'Siamese GRU'] + econ_cols
    print(f"\n=== LEARNED ENSEMBLE WEIGHTS (9 Features) ===")
    for name, w in zip(feature_names, weights):
        print(f"  {name:20s}: {w:.2%}")
    
    # Evaluate stacked model
    meta_preds = meta_model.predict_proba(X_stack)[:, 1]
    print(f"\nStacked Model AUC: {roc_auc_score(y_target, meta_preds):.4f}")
    
    # Save weights for use in submission
    weight_dict = {
        'feature_names': feature_names,
        'weights': weights.tolist(),
        'xgb_weight': weights[0],
        'dl_weight': weights[1],
        'econ_weights': dict(zip(econ_cols, weights[2:].tolist()))
    }
    joblib.dump(weight_dict, os.path.join(base_dir, 'submission', 'ensemble_weights.joblib'))
    print(f"\nWeights saved to submission/ensemble_weights.joblib")

if __name__ == "__main__":
    learn_weights()
