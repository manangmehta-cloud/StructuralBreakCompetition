"""
Train ElasticNet with Optuna for L1/L2 regularization tuning.
Uses all 178 features with 10-fold CV.
"""
import os
import sys
import numpy as np
import pandas as pd
import joblib
import optuna
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score

# Setup paths
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(base_dir, 'submission'))

from features import extract_features_with_contagion

optuna.logging.set_verbosity(optuna.logging.WARNING)


def train_elasticnet():
    print("=== Training ElasticNet with Optuna Tuning ===\n")
    
    # Load data
    data_dir = os.path.join(base_dir, "data")
    X_train = pd.read_parquet(os.path.join(data_dir, "X_train.parquet"), engine='fastparquet')
    y_train = pd.read_parquet(os.path.join(data_dir, "y_train.parquet"), engine='fastparquet')
    
    print("Extracting features (178 features)...")
    features = extract_features_with_contagion(X_train)
    
    # Align
    common_ids = features.index.intersection(y_train.index)
    X_feat = features.loc[common_ids].fillna(0).replace([np.inf, -np.inf], 0)
    y = y_train.loc[common_ids, 'structural_breakpoint'].astype(int)
    
    print(f"Dataset: {X_feat.shape[0]} samples, {X_feat.shape[1]} features")
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_feat)
    
    # Optuna objective
    def objective(trial):
        # Sample hyperparameters
        C = trial.suggest_float('C', 1e-4, 10.0, log=True)  # Inverse regularization strength
        l1_ratio = trial.suggest_float('l1_ratio', 0.0, 1.0)  # 0=L2, 1=L1
        
        # Create ElasticNet LogisticRegression
        model = LogisticRegression(
            penalty='elasticnet',
            solver='saga',
            C=C,
            l1_ratio=l1_ratio,
            max_iter=1000,
            random_state=42,
            n_jobs=-1
        )
        
        # 5-fold CV for speed during tuning
        scores = cross_val_score(model, X_scaled, y, cv=5, scoring='roc_auc', n_jobs=-1)
        return scores.mean()
    
    # Run Optuna
    print("\n--- Optuna Tuning (50 trials) ---")
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=50, show_progress_bar=True)
    
    best_params = study.best_params
    print(f"\nBest params: C={best_params['C']:.4f}, l1_ratio={best_params['l1_ratio']:.4f}")
    print(f"Best CV AUC: {study.best_value:.4f}")
    
    # Train 10-fold models with best params
    print("\n--- Training 10-Fold Models ---")
    kf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    
    oof_preds = np.zeros(len(X_scaled))
    models = []
    fold_aucs = []
    
    for fold, (tr_idx, val_idx) in enumerate(kf.split(X_scaled, y)):
        X_tr, X_val = X_scaled[tr_idx], X_scaled[val_idx]
        y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]
        
        model = LogisticRegression(
            penalty='elasticnet',
            solver='saga',
            C=best_params['C'],
            l1_ratio=best_params['l1_ratio'],
            max_iter=1000,
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_tr, y_tr)
        
        preds = model.predict_proba(X_val)[:, 1]
        oof_preds[val_idx] = preds
        
        auc = roc_auc_score(y_val, preds)
        fold_aucs.append(auc)
        models.append(model)
        
        print(f"  Fold {fold+1}/10 - AUC: {auc:.4f}")
    
    # Overall OOF AUC
    oof_auc = roc_auc_score(y, oof_preds)
    print(f"\n=== ElasticNet OOF AUC: {oof_auc:.4f} ===")
    print(f"Fold AUC std: {np.std(fold_aucs):.4f}")
    
    # Feature importance (coefficients)
    avg_coefs = np.mean([m.coef_[0] for m in models], axis=0)
    top_features = pd.Series(np.abs(avg_coefs), index=X_feat.columns).nlargest(20)
    print(f"\nTop 20 Features (by abs coefficient):")
    for feat, coef in top_features.items():
        print(f"  {feat}: {coef:.4f}")
    
    # Save
    model_dir = os.path.join(base_dir, "submission")
    joblib.dump(models, os.path.join(model_dir, "elasticnet_models.joblib"))
    joblib.dump(scaler, os.path.join(model_dir, "elasticnet_scaler.joblib"))
    joblib.dump(best_params, os.path.join(model_dir, "elasticnet_params.joblib"))
    print(f"\nSaved to {model_dir}/elasticnet_*.joblib")
    
    return oof_auc, best_params


if __name__ == "__main__":
    train_elasticnet()
