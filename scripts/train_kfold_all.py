"""
Train 5-Fold Ensemble with Feature Selection

This script performs the final SOTA training:
1. Feature Engineering
2. Feature Selection (removing highly correlated features)
3. 5-Fold Stratified Cross-Validation
   - Training 5 XGBoost models
   - Training 5 Siamese GRU models
4. Saving all models and artifacts
5. Reporting CV performance
"""
import os
import sys
import pandas as pd
import numpy as np
import joblib
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.calibration import CalibratedClassifierCV
import xgboost as xgb

# Add submission dir to path
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(base_dir, 'submission'))

from features import extract_features_with_contagion as extract_features
# Import from train_dl (ensure it has our latest architecture)
from train_dl import TimeSeriesPairDataset, SiameseGRU, auc_loss

def train_kfold_sota():
    print("=== Training SOTA 5-Fold Ensemble ===\n")
    
    data_dir = os.path.join(base_dir, "data")
    X_path = os.path.join(data_dir, "X_train.parquet")
    y_path = os.path.join(data_dir, "y_train.parquet")
    
    submission_dir = os.path.join(base_dir, "submission")
    
    print("Loading data...")
    X_train_full = pd.read_parquet(X_path, engine='fastparquet', index=False)
    y_train_full = pd.read_parquet(y_path, engine='fastparquet')
    
    print("Extracting features...")
    features = extract_features(X_train_full) # This already includes all econometric scores
    
    # Align
    common_ids = features.index.intersection(y_train_full.index)
    X_feat = features.loc[common_ids].fillna(0)
    y_target = y_train_full.loc[common_ids, "structural_breakpoint"].astype(int)
    
    # --- Feature Selection: Correlation Filter ---
    print("\nFeature Selection: Removing Highly Correlated Features (>0.95)...")
    corr_matrix = X_feat.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > 0.95)]
    
    print(f"Dropping {len(to_drop)} features: {to_drop}")
    X_feat_selected = X_feat.drop(columns=to_drop)
    selected_features = X_feat_selected.columns.tolist()
    
    # Save selected feature names
    joblib.dump(selected_features, os.path.join(submission_dir, 'selected_features.joblib'))
    
    # --- Preprocessing ---
    print("Fitting Scaler and PCA on Selected Features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_feat_selected)
    
    pca = PCA(n_components=5)
    X_pca = pca.fit_transform(X_scaled)
    X_final = np.hstack([X_scaled, X_pca])
    
    # Save preprocessors
    joblib.dump(scaler, os.path.join(submission_dir, 'scaler.joblib'))
    joblib.dump(pca, os.path.join(submission_dir, 'pca.joblib'))
    
    # --- Load Optimized Hyperparameters ---
    try:
        opt_params = joblib.load('optimized_params.joblib')
        print("\nLoaded Optimized Parameters!")
        xgb_params = opt_params['xgb']
        # Ensure correct objective/eval metric
        xgb_params.update({
            'objective': 'binary:logistic',
            'eval_metric': 'auc',
            'n_jobs': -1,
            'verbosity': 0
        })
        dl_params = opt_params['dl']
    except:
        print("\nOptimized parameters not found or failed to load. Using Defaults.")
        # Default regularized params
        xgb_params = {
            'n_estimators': 500,
            'max_depth': 3,
            'learning_rate': 0.05,
            'subsample': 0.6,
            'colsample_bytree': 0.6,
            'reg_lambda': 1.0,
            'reg_alpha': 0.1,
            'min_child_weight': 5,
            'eval_metric': 'auc',
            'early_stopping_rounds': 50,
            'n_jobs': -1
        }
        dl_params = {'hidden_dim': 64, 'dropout': 0.3, 'lr': 0.001}

    # --- 5-Fold CV Training ---
    print(f"\nStarting 5-Fold Cross-Validation...")
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    oof_xgb = np.zeros(len(y_target))
    oof_dl = np.zeros(len(y_target))
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"DL Device: {device}")
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X_final, y_target)):
        print(f"\n--- Fold {fold+1}/5 ---")
        
        # Split Data
        X_tr, X_val = X_final[train_idx], X_final[val_idx]
        y_tr, y_val = y_target.iloc[train_idx], y_target.iloc[val_idx]
        
        # 1. Train XGBoost with Platt Scaling Calibration
        base_xgb = xgb.XGBClassifier(**xgb_params)
        # Wrap with CalibratedClassifierCV for probability calibration
        model_xgb = CalibratedClassifierCV(base_xgb, method='sigmoid', cv=3)
        model_xgb.fit(X_tr, y_tr)
        print(f"XGBoost Calibrated (Platt Scaling)")
        
        # Predict OOF
        oof_xgb[val_idx] = model_xgb.predict_proba(X_val)[:, 1]
        
        # Save Model
        joblib.dump(model_xgb, os.path.join(submission_dir, f'xgb_fold_{fold}.joblib'))
        
        # 2. Train Siamese GRU
        # Prepare datasets (use raw data ID lookup)
        train_ids = common_ids[train_idx]
        val_ids = common_ids[val_idx]
        
        X_tr_raw = X_train_full[X_train_full['id'].isin(train_ids)] if 'id' in X_train_full.columns else X_train_full.loc[train_ids]
        X_val_raw = X_train_full[X_train_full['id'].isin(val_ids)] if 'id' in X_train_full.columns else X_train_full.loc[val_ids]
        
        ds_tr = TimeSeriesPairDataset(X_tr_raw, y_train_full.loc[train_ids], max_len=100)
        ds_val = TimeSeriesPairDataset(X_val_raw, y_train_full.loc[val_ids], max_len=100)
        
        loader_tr = DataLoader(ds_tr, batch_size=64, shuffle=True)
        loader_val = DataLoader(ds_val, batch_size=256, shuffle=False)
        
        model_dl = SiameseGRU(input_dim=1, hidden_dim=dl_params.get('hidden_dim', 64), dropout=dl_params.get('dropout', 0.3)).to(device)
        optimizer = optim.Adam(model_dl.parameters(), lr=dl_params.get('lr', 0.001))
        bce_criterion = nn.BCELoss()
        
        model_dl.train()
        for epoch in range(25): # sufficient epochs
            for x0, x1, y in loader_tr:
                if len(y) < 2: continue
                x0, x1, y_batch = x0.to(device), x1.to(device), y.to(device)
                optimizer.zero_grad()
                out = model_dl(x0, x1)
                if out.dim() == 0: out = out.unsqueeze(0)
                loss = auc_loss(out, y_batch, bce_criterion)
                loss.backward()
                optimizer.step()
        
        # Predict OOF DL
        model_dl.eval()
        preds = []
        with torch.no_grad():
            for x0, x1, y in loader_val:
                x0, x1 = x0.to(device), x1.to(device)
                out = model_dl(x0, x1)
                if out.dim() == 0: out = out.unsqueeze(0)
                preds.append(out.cpu().numpy())
        
        if preds:
            oof_dl[val_idx] = np.concatenate(preds)
            
        # Save Model
        torch.save(model_dl.state_dict(), os.path.join(submission_dir, f'dl_fold_{fold}.pth'))
        
    print("\n--- Cross-Validation Results ---")
    auc_xgb = roc_auc_score(y_target, oof_xgb)
    auc_dl = roc_auc_score(y_target, oof_dl)
    
    print(f"OOF AUC XGBoost: {auc_xgb:.4f}")
    print(f"OOF AUC Siamese GRU: {auc_dl:.4f}")
    
    # Calculate Composite Econometric Score (robust features, no t-test)
    econ_cols = ['mannwhitney_score', 'levene_score', 'ansari_score', 'mood_score', 'ks_stat', 'wasserstein', 'mad_diff', 'huber_diff']
    econ_scores = X_feat[econ_cols].fillna(0.5)
    econ_composite = econ_scores.mean(axis=1)
    auc_econ = roc_auc_score(y_target, econ_composite)
    print(f"AUC Econometric Composite: {auc_econ:.4f}")
    
    # Ensemble Score with learned weights (XGB 34%, GRU 35%, Econ 31%)
    ensemble_preds = 0.34 * oof_xgb + 0.35 * oof_dl + 0.31 * econ_composite
    auc_ensemble = roc_auc_score(y_target, ensemble_preds)
    print(f"\nFinal Ensemble CV AUC: {auc_ensemble:.4f}")

if __name__ == "__main__":
    train_kfold_sota()
