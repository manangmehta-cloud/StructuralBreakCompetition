"""
10-Fold Bagged 3-GBDT Ensemble for Structural Break Detection

Based on Julian Mukaj's 4th place solution (0.8947 AUC):
- 3 GBDT variants: LightGBM, XGBoost, CatBoost
- 10-fold bagging for each model
- Optuna hyperparameter tuning for AUC
- Simple averaging ensemble

This script ONLY uses extracted features (no raw time series like GRU).
"""
import os
import sys
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import optuna
from optuna.samplers import TPESampler

# GBDT imports
import lightgbm as lgb
import xgboost as xgb
import catboost as cb

# Add submission dir to path
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(base_dir, 'submission'))

from features import extract_features_with_contagion as extract_features

# ============================================================
# OPTUNA OBJECTIVE FUNCTIONS
# ============================================================

def lgb_objective(trial, X, y, n_splits=5):
    """Optuna objective for LightGBM."""
    params = {
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'verbosity': -1,
        'n_jobs': -1,
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'num_leaves': trial.suggest_int('num_leaves', 16, 256),
        'max_depth': trial.suggest_int('max_depth', 3, 12),
        'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.4, 1.0),
        'subsample': trial.suggest_float('subsample', 0.4, 1.0),
        'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
    }
    
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    aucs = []
    
    for train_idx, val_idx in cv.split(X, y):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        model = lgb.LGBMClassifier(**params)
        model.fit(X_train, y_train, 
                  eval_set=[(X_val, y_val)],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
        
        preds = model.predict_proba(X_val)[:, 1]
        aucs.append(roc_auc_score(y_val, preds))
    
    return np.mean(aucs)


def xgb_objective(trial, X, y, n_splits=5):
    """Optuna objective for XGBoost."""
    params = {
        'objective': 'binary:logistic',
        'eval_metric': 'auc',
        'tree_method': 'hist',
        'verbosity': 0,
        'n_jobs': -1,
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'max_depth': trial.suggest_int('max_depth', 3, 12),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 20),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.4, 1.0),
        'subsample': trial.suggest_float('subsample', 0.4, 1.0),
        'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
    }
    
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    aucs = []
    
    for train_idx, val_idx in cv.split(X, y):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        model = xgb.XGBClassifier(**params, callbacks=[xgb.callback.EarlyStopping(rounds=50, save_best=True, maximize=True)])
        model.fit(X_train, y_train,
                  eval_set=[(X_val, y_val)],
                  verbose=False)
        
        preds = model.predict_proba(X_val)[:, 1]
        aucs.append(roc_auc_score(y_val, preds))
    
    return np.mean(aucs)


def cb_objective(trial, X, y, n_splits=5):
    """Optuna objective for CatBoost."""
    params = {
        'loss_function': 'Logloss',
        'eval_metric': 'AUC',
        'verbose': 0,
        'thread_count': -1,
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'depth': trial.suggest_int('depth', 3, 10),
        'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1e-8, 10.0, log=True),
        'random_strength': trial.suggest_float('random_strength', 0.0, 10.0),
        'bagging_temperature': trial.suggest_float('bagging_temperature', 0.0, 10.0),
        'iterations': trial.suggest_int('iterations', 100, 1000),
    }
    
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    aucs = []
    
    for train_idx, val_idx in cv.split(X, y):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        model = cb.CatBoostClassifier(**params)
        model.fit(X_train, y_train,
                  eval_set=(X_val, y_val),
                  early_stopping_rounds=50)
        
        preds = model.predict_proba(X_val)[:, 1]
        aucs.append(roc_auc_score(y_val, preds))
    
    return np.mean(aucs)


# ============================================================
# TRAINING PIPELINE
# ============================================================

def train_gbdt_ensemble(n_optuna_trials=30, n_folds=10):
    """Train 10-fold bagged 3-GBDT ensemble."""
    print("=== Training 10-Fold Bagged 3-GBDT Ensemble ===\n")
    
    # 1. Load and prepare data
    data_dir = os.path.join(base_dir, "data")
    X_path = os.path.join(data_dir, "X_train.parquet")
    y_path = os.path.join(data_dir, "y_train.parquet")
    submission_dir = os.path.join(base_dir, "submission")
    
    print("Loading data...")
    X_train_raw = pd.read_parquet(X_path, engine='fastparquet', index=False)
    y_train_df = pd.read_parquet(y_path, engine='fastparquet')
    
    print("Extracting features (including PC contagion)...")
    features = extract_features(X_train_raw)
    
    # Align
    common_ids = features.index.intersection(y_train_df.index)
    X = features.loc[common_ids].fillna(0).replace([np.inf, -np.inf], 0)
    y = y_train_df.loc[common_ids, "structural_breakpoint"].astype(int)
    
    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features\n")
    
    # 2. Optuna Hyperparameter Tuning
    print(f"--- Optuna Tuning ({n_optuna_trials} trials per model) ---")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    
    # LightGBM
    print("Tuning LightGBM...")
    lgb_study = optuna.create_study(direction='maximize', sampler=TPESampler(seed=42))
    lgb_study.optimize(lambda trial: lgb_objective(trial, X, y), n_trials=n_optuna_trials)
    lgb_best_params = lgb_study.best_params
    print(f"  LightGBM Best AUC: {lgb_study.best_value:.4f}")
    
    # XGBoost
    print("Tuning XGBoost...")
    xgb_study = optuna.create_study(direction='maximize', sampler=TPESampler(seed=42))
    xgb_study.optimize(lambda trial: xgb_objective(trial, X, y), n_trials=n_optuna_trials)
    xgb_best_params = xgb_study.best_params
    print(f"  XGBoost Best AUC: {xgb_study.best_value:.4f}")
    
    # CatBoost
    print("Tuning CatBoost...")
    cb_study = optuna.create_study(direction='maximize', sampler=TPESampler(seed=42))
    cb_study.optimize(lambda trial: cb_objective(trial, X, y), n_trials=n_optuna_trials)
    cb_best_params = cb_study.best_params
    print(f"  CatBoost Best AUC: {cb_study.best_value:.4f}\n")
    
    # 3. 10-Fold Bagged Training
    print(f"--- Training {n_folds}-Fold Bagged Models ---")
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    
    lgb_models = []
    xgb_models = []
    cb_models = []
    
    oof_lgb = np.zeros(len(y))
    oof_xgb = np.zeros(len(y))
    oof_cb = np.zeros(len(y))
    
    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y)):
        print(f"Fold {fold+1}/{n_folds}...")
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        # LightGBM
        lgb_model = lgb.LGBMClassifier(**{**lgb_best_params, 'objective': 'binary', 'metric': 'auc', 'verbosity': -1})
        lgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(50, verbose=False)])
        lgb_models.append(lgb_model)
        oof_lgb[val_idx] = lgb_model.predict_proba(X_val)[:, 1]
        
        # XGBoost
        xgb_model = xgb.XGBClassifier(**{**xgb_best_params, 'objective': 'binary:logistic', 'eval_metric': 'auc', 'verbosity': 0}, callbacks=[xgb.callback.EarlyStopping(rounds=50, save_best=True, maximize=True)])
        xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        xgb_models.append(xgb_model)
        oof_xgb[val_idx] = xgb_model.predict_proba(X_val)[:, 1]
        
        # CatBoost
        cb_model = cb.CatBoostClassifier(**{**cb_best_params, 'loss_function': 'Logloss', 'eval_metric': 'AUC', 'verbose': 0})
        cb_model.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=50)
        cb_models.append(cb_model)
        oof_cb[val_idx] = cb_model.predict_proba(X_val)[:, 1]
    
    # 4. Evaluate OOF
    print("\n--- Out-of-Fold Results ---")
    lgb_auc = roc_auc_score(y, oof_lgb)
    xgb_auc = roc_auc_score(y, oof_xgb)
    cb_auc = roc_auc_score(y, oof_cb)
    
    print(f"LightGBM OOF AUC: {lgb_auc:.4f}")
    print(f"XGBoost OOF AUC:  {xgb_auc:.4f}")
    print(f"CatBoost OOF AUC: {cb_auc:.4f}")
    
    # Simple averaging ensemble
    oof_ensemble = (oof_lgb + oof_xgb + oof_cb) / 3
    ensemble_auc = roc_auc_score(y, oof_ensemble)
    print(f"\nEnsemble (Avg) OOF AUC: {ensemble_auc:.4f}")
    
    # 5. Save models
    print("\nSaving models...")
    joblib.dump(lgb_models, os.path.join(submission_dir, 'lgb_models.joblib'))
    joblib.dump(xgb_models, os.path.join(submission_dir, 'xgb_models.joblib'))
    joblib.dump(cb_models, os.path.join(submission_dir, 'cb_models.joblib'))
    joblib.dump({
        'lgb_params': lgb_best_params,
        'xgb_params': xgb_best_params,
        'cb_params': cb_best_params
    }, os.path.join(submission_dir, 'gbdt_best_params.joblib'))
    
    print("Done!")
    return ensemble_auc


if __name__ == "__main__":
    train_gbdt_ensemble(n_optuna_trials=30, n_folds=10)
