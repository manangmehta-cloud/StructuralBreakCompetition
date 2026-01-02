"""
Hyperparameter Optimization using Optuna

Optimizes XGBoost and Siamese GRU hyperparameters.
"""
import os
import sys
import pandas as pd
import numpy as np
import joblib
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import xgboost as xgb
import optuna

# Add submission dir to path
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(base_dir, 'submission'))

from features import extract_features_with_contagion as extract_features
# We'll redefine minimal dataset/model here to avoid import issues or dependency on specific file states
# But actually reusing them is better if stable.
try:
    from train_dl import TimeSeriesPairDataset, SiameseGRU, auc_loss
except ImportError:
    # Fallback if imports fail, but they should work since we appended path
    print("Could not import train_dl, make sure it exists.")
    sys.exit(1)

def optimize():
    print("=== Hyperparameter Optimization with Optuna ===\n")
    
    data_dir = os.path.join(base_dir, "data")
    X_path = os.path.join(data_dir, "X_train.parquet")
    y_path = os.path.join(data_dir, "y_train.parquet")
    
    print("Loading data...")
    X_train_full = pd.read_parquet(X_path, engine='fastparquet', index=False)
    y_train_full = pd.read_parquet(y_path, engine='fastparquet')
    
    print("Extracting features (this may take a moment)...")
    features = extract_features(X_train_full)
    
    # Align
    common_ids = features.index.intersection(y_train_full.index)
    X_feat = features.loc[common_ids].fillna(0)
    y_target = y_train_full.loc[common_ids, "structural_breakpoint"].astype(int)
    
    # Preprocessing
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_feat)
    
    pca = PCA(n_components=5)
    X_pca = pca.fit_transform(X_scaled)
    
    X_final = np.hstack([X_scaled, X_pca])
    
    # --- 1. Optimize XGBoost ---
    print("\n--- Optimizing XGBoost ---")
    
    def objective_xgb(trial):
        param = {
            'verbosity': 0,
            'objective': 'binary:logistic',
            'eval_metric': 'auc',
            'n_jobs': -1,
            # Optimizable params
            'max_depth': trial.suggest_int('max_depth', 2, 7),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2),
            'n_estimators': trial.suggest_int('n_estimators', 200, 800),
            'subsample': trial.suggest_float('subsample', 0.5, 0.9),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 0.9),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
            'reg_alpha': trial.suggest_float('reg_alpha', 0.0, 5.0),
            'reg_lambda': trial.suggest_float('reg_lambda', 0.0, 5.0),
            'early_stopping_rounds': 30,
        }
        
        # 3-Fold CV for speed
        kf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        aucs = []
        
        for tr_idx, val_idx in kf.split(X_final, y_target):
            X_tr, X_val = X_final[tr_idx], X_final[val_idx]
            y_tr, y_val = y_target.iloc[tr_idx], y_target.iloc[val_idx]
            
            model = xgb.XGBClassifier(**param)
            # Early stopping check
            model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
            preds = model.predict_proba(X_val)[:, 1]
            aucs.append(roc_auc_score(y_val, preds))
            
        return np.mean(aucs)

    study_xgb = optuna.create_study(direction='maximize')
    study_xgb.optimize(objective_xgb, n_trials=20)  # 20 trials
    
    print("\nBest XGB Params:")
    print(study_xgb.best_params)
    
    # --- 2. Optimize Siamese GRU ---
    # Optimizing GRU is slower, so we do fewer trials and simpler search
    print("\n--- Optimizing Siamese GRU ---")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def objective_dl(trial):
        # Params
        hidden_dim = trial.suggest_categorical('hidden_dim', [32, 64, 128])
        dropout = trial.suggest_float('dropout', 0.1, 0.5)
        lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
        epochs = 15 # Fixed to keep it fast
        
        kf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        aucs = []
        
        # We need to construct dataset objects
        # To avoid re-processing sequences constantly, we can pre-process them if memory allows
        # But TimeSeriesPairDataset does it in init. 
        # For optimization speed, we use a subset of data or just 2 folds? 
        # Using 3 folds on full data is slow. Let's use 3 folds but only train on 20% of data? No, accuracy matters.
        # We will just do fewer trials.
        
        for i, (tr_idx, val_idx) in enumerate(kf.split(common_ids, y_target)):
            if i > 0: break # Only check 1 fold for speed during hyperopt, or maybe 2
            
            train_ids = common_ids[tr_idx]
            val_ids = common_ids[val_idx]
            
            # Simple subset
            X_tr_raw = X_train_full[X_train_full['id'].isin(train_ids)] if 'id' in X_train_full.columns else X_train_full.loc[train_ids]
            X_val_raw = X_train_full[X_train_full['id'].isin(val_ids)] if 'id' in X_train_full.columns else X_train_full.loc[val_ids]
            
            ds_tr = TimeSeriesPairDataset(X_tr_raw, y_train_full.loc[train_ids], max_len=100)
            ds_val = TimeSeriesPairDataset(X_val_raw, y_train_full.loc[val_ids], max_len=100)
            
            loader_tr = DataLoader(ds_tr, batch_size=64, shuffle=True)
            loader_val = DataLoader(ds_val, batch_size=256)
            
            model = SiameseGRU(input_dim=1, hidden_dim=hidden_dim, dropout=dropout).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            bce_criterion = nn.BCELoss()
            
            # Train
            model.train()
            for epoch in range(epochs):
                for x0, x1, y in loader_tr:
                    if len(y) < 2: continue
                    x0, x1, y = x0.to(device), x1.to(device), y.to(device)
                    optimizer.zero_grad()
                    out = model(x0, x1)
                    if out.dim() == 0: out = out.unsqueeze(0)
                    # use local auc_loss definition or import
                    # We'll redefine concise version here
                    bce = bce_criterion(out, y)
                    # Pairwise (simplified for speed)
                    loss = bce # Just optimize BCE for speed in hyperopt? Or stick to AUC loss. 
                    # Stick to AUC loss
                    pos_mask = (y==1)
                    neg_mask = (y==0)
                    if pos_mask.sum()>0 and neg_mask.sum()>0:
                        pos = out[pos_mask]
                        neg = out[neg_mask]
                        n = min(len(pos), len(neg), 16)
                        pairwise = torch.sigmoid(neg[:n].unsqueeze(1) - pos[:n].unsqueeze(0) + 0.1).mean()
                        loss = loss + 0.5 * pairwise
                    
                    loss.backward()
                    optimizer.step()
            
            # Eval
            model.eval()
            preds = []
            targets = []
            with torch.no_grad():
                for x0, x1, y in loader_val:
                    x0, x1 = x0.to(device), x1.to(device)
                    out = model(x0, x1)
                    if out.dim() == 0: out = out.unsqueeze(0)
                    preds.append(out.cpu().numpy())
                    targets.append(y.numpy())
            
            preds = np.concatenate(preds)
            targets = np.concatenate(targets)
            aucs.append(roc_auc_score(targets, preds))
            
        return np.mean(aucs)

    study_dl = optuna.create_study(direction='maximize')
    study_dl.optimize(objective_dl, n_trials=10) # 10 trials for DL
    
    print("\nBest DL Params:")
    print(study_dl.best_params)
    
    # Save optimized params
    best_params = {
        'xgb': study_xgb.best_params,
        'dl': study_dl.best_params
    }
    joblib.dump(best_params, 'optimized_params.joblib')
    print("\nOptimized parameters saved to optimized_params.joblib")

if __name__ == "__main__":
    optimize()
