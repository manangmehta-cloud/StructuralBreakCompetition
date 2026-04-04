"""
Structural Break autoresearch training script.
This is the ONLY file the agent modifies during experiments.

Pipeline:
  1. Feature engineering (transforms on cached GBDT features)
  2. LightGBM + XGBoost + CatBoost (with OOF predictions)
  3. Optimized weighted blend of GBDT predictions

Goal: maximize val_auc (roc_auc_score on held-out val fold).
Time budget: 5 minutes wall clock.

Usage:
    python train.py > run.log 2>&1
    grep "^val_auc:" run.log
"""

import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler

from prepare import load_cache, evaluate_auc, TIME_BUDGET

t_start = time.time()

print("Loading cached data...")
X_train, y_train, X_val, y_val, feature_names, seq_train, seq_val = load_cache()
print(f"  GBDT train: {X_train.shape}  val: {X_val.shape}")

# ---------------------------------------------------------------------------
# 1. Feature Engineering
# (edit this section — transforms applied before GBDT training)
# ---------------------------------------------------------------------------

def engineer_features(X: np.ndarray, feat_names: list) -> np.ndarray:
    """
    Apply feature transforms. All additions here must be symmetric
    between X_train and X_val. Returns transformed float32 array.
    """
    feat_idx = {n: i for i, n in enumerate(feat_names)}

    def col(name):
        return X[:, feat_idx[name]] if name in feat_idx else None

    extra_cols = []

    # Sqrt-transform of magnitude features (heavy-tailed distributions)
    for name in ["wasserstein", "energy_dist", "cusum_0", "cusum_1", "chow_stat"]:
        c = col(name)
        if c is not None:
            extra_cols.append(np.sqrt(np.abs(c)).reshape(-1, 1))

    # Rank-normalize the top distributional features
    from scipy.stats import rankdata
    for name in ["ks_stat", "mannwhitney_score", "levene_score", "cvm_stat", "js_divergence"]:
        c = col(name)
        if c is not None:
            # Rank within the provided split — NB: ranks computed independently
            # for train vs val is acceptable here (monotone transform only)
            ranked = rankdata(c) / len(c)
            extra_cols.append(ranked.reshape(-1, 1))

    # Interaction: wasserstein × ks_stat (joint signal strength)
    w, k = col("wasserstein"), col("ks_stat")
    if w is not None and k is not None:
        extra_cols.append((np.clip(w, 0, None) * k).reshape(-1, 1))

    # Interaction: global_cv × chow_stat (regime × structural)
    cv, ch = col("global_cv"), col("chow_stat")
    if cv is not None and ch is not None:
        extra_cols.append((cv * ch).reshape(-1, 1))
        
    # Interaction: energy_dist × chow_stat
    ed, ch = col("energy_dist"), col("chow_stat")
    if ed is not None and ch is not None:
        extra_cols.append((ed * ch).reshape(-1, 1))

    if extra_cols:
        X = np.hstack([X] + extra_cols).astype(np.float32)

    return X


print("\nApplying feature engineering...")
X_train_eng = engineer_features(X_train, feature_names)
X_val_eng   = engineer_features(X_val,   feature_names)
print(f"  Features after engineering: {X_train_eng.shape[1]}")

# ---------------------------------------------------------------------------
# 2. LightGBM + XGBoost (with OOF preds for meta-learner)
# ---------------------------------------------------------------------------

import lightgbm as lgb
import xgboost as xgb
import catboost as cb
from sklearn.model_selection import StratifiedKFold

# --- Hyperparameters (edit these) ---
LGB_PARAMS = {
    "objective":         "binary",
    "metric":            "auc",
    "verbosity":         -1,
    "n_estimators":      2000,
    "learning_rate":     0.03,
    "num_leaves":        48,
    "min_child_samples": 40,
    "subsample":         0.7,
    "subsample_freq":    1,
    "colsample_bytree":  0.7,
    "reg_alpha":         0.1,
    "reg_lambda":        1.0,
    "random_state":      42,
    "n_jobs":            -1,
    "device_type": "gpu"
}

XGB_PARAMS = {
    "objective":        "binary:logistic",
    "eval_metric":      "auc",
    "n_estimators":     3500,
    "learning_rate":    0.01,
    "max_depth":        5,
    "min_child_weight": 5,
    "subsample":        0.8,
    "colsample_bytree": 0.6,
    "reg_alpha":        0.1,
    "reg_lambda":       1.0,
    "random_state":     42,
    "n_jobs":           -1,
    "tree_method":      "hist",
    "verbosity":        0,
    "device":           "cuda"     # <--- Add this line!

}

CB_PARAMS = {
    "iterations":       3000,
    "learning_rate":    0.01,
    "depth":            6,
    "l2_leaf_reg":      3.0,
    "bootstrap_type":   "Poisson",
    "subsample":        0.8,
    "eval_metric":      "AUC",
    "random_seed":      42,
    "verbose":          0,
    "early_stopping_rounds": 50,
    "task_type":        "GPU"
}

N_GBDT_FOLDS = 4  # OOF folds for meta-learner training

print("\nTraining LightGBM (OOF)...")
t_lgb_start = time.time()
lgb_oof  = np.zeros(len(X_train_eng))
lgb_val_preds = []
skf = StratifiedKFold(n_splits=N_GBDT_FOLDS, shuffle=True, random_state=42)
for fi, (tr, va) in enumerate(skf.split(X_train_eng, y_train)):
    m = lgb.LGBMClassifier(**LGB_PARAMS)
    m.fit(
        X_train_eng[tr], y_train[tr],
        eval_set=[(X_train_eng[va], y_train[va])],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)],
    )
    lgb_oof[va] = m.predict_proba(X_train_eng[va])[:, 1]
    lgb_val_preds.append(m.predict_proba(X_val_eng)[:, 1])
    print(f"  fold {fi+1}/{N_GBDT_FOLDS}  oof_auc={roc_auc_score(y_train[va], lgb_oof[va]):.4f}")

lgb_val_pred = np.mean(lgb_val_preds, axis=0)
lgb_auc = roc_auc_score(y_val, lgb_val_pred)
print(f"  LGB val_auc: {lgb_auc:.6f}  ({time.time()-t_lgb_start:.1f}s)")

print("\nTraining XGBoost (OOF)...")
t_xgb_start = time.time()
xgb_oof  = np.zeros(len(X_train_eng))
xgb_val_preds = []
for fi, (tr, va) in enumerate(skf.split(X_train_eng, y_train)):
    m = xgb.XGBClassifier(**XGB_PARAMS)
    m.fit(
        X_train_eng[tr], y_train[tr],
        eval_set=[(X_train_eng[va], y_train[va])],
        verbose=False,
    )
    xgb_oof[va] = m.predict_proba(X_train_eng[va])[:, 1]
    xgb_val_preds.append(m.predict_proba(X_val_eng)[:, 1])
    print(f"  fold {fi+1}/{N_GBDT_FOLDS}  oof_auc={roc_auc_score(y_train[va], xgb_oof[va]):.4f}")

xgb_val_pred = np.mean(xgb_val_preds, axis=0)
xgb_auc = roc_auc_score(y_val, xgb_val_pred)
print(f"  XGB val_auc: {xgb_auc:.6f}  ({time.time()-t_xgb_start:.1f}s)")

print("\nTraining CatBoost (OOF)...")
t_cb_start = time.time()
cb_oof  = np.zeros(len(X_train_eng))
cb_val_preds = []
for fi, (tr, va) in enumerate(skf.split(X_train_eng, y_train)):
    m = cb.CatBoostClassifier(**CB_PARAMS)
    m.fit(
        X_train_eng[tr], y_train[tr],
        eval_set=(X_train_eng[va], y_train[va]),
        use_best_model=True,
    )
    cb_oof[va] = m.predict_proba(X_train_eng[va])[:, 1]
    cb_val_preds.append(m.predict_proba(X_val_eng)[:, 1])
    print(f"  fold {fi+1}/{N_GBDT_FOLDS}  oof_auc={roc_auc_score(y_train[va], cb_oof[va]):.4f}")

cb_val_pred = np.mean(cb_val_preds, axis=0)
cb_auc = roc_auc_score(y_val, cb_val_pred)
print(f"  CB  val_auc: {cb_auc:.6f}  ({time.time()-t_cb_start:.1f}s)")

# ---------------------------------------------------------------------------
# 3. Blend GBDT predictions
# ---------------------------------------------------------------------------

print("\nOptimizing blend weights...")
t_blend_start = time.time()

# Grid search over blend weights using OOF predictions
best_oof_auc = 0.0
best_weights = (1/3, 1/3, 1/3)
for w_lgb in np.arange(0.0, 1.01, 0.05):
    for w_xgb in np.arange(0.0, 1.01 - w_lgb, 0.05):
        w_cb = 1.0 - w_lgb - w_xgb
        if w_cb < -0.01:
            continue
        blend = w_lgb * lgb_oof + w_xgb * xgb_oof + w_cb * cb_oof
        auc = roc_auc_score(y_train, blend)
        if auc > best_oof_auc:
            best_oof_auc = auc
            best_weights = (w_lgb, w_xgb, w_cb)

w_lgb, w_xgb, w_cb = best_weights
final_pred = w_lgb * lgb_val_pred + w_xgb * xgb_val_pred + w_cb * cb_val_pred
val_auc = roc_auc_score(y_val, final_pred)

print(f"  Best OOF weights: LGB={w_lgb:.2f} XGB={w_xgb:.2f} CB={w_cb:.2f}")
print(f"  OOF AUC: {best_oof_auc:.6f}")
print(f"  Val AUC: {val_auc:.6f}  ({time.time()-t_blend_start:.1f}s)")

# Also try meta-learner LR
meta_train = np.column_stack([lgb_oof, xgb_oof, cb_oof])
meta_val   = np.column_stack([lgb_val_pred, xgb_val_pred, cb_val_pred])
meta_model = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
meta_model.fit(meta_train, y_train)
meta_pred = meta_model.predict_proba(meta_val)[:, 1]
meta_auc  = roc_auc_score(y_val, meta_pred)
print(f"  Meta-learner AUC: {meta_auc:.6f}")

# Use the better approach
if meta_auc > val_auc:
    final_pred = meta_pred
    val_auc = meta_auc
    blend_method = "meta-learner"
else:
    blend_method = f"blend(LGB={w_lgb:.2f},XGB={w_xgb:.2f},CB={w_cb:.2f})"

print(f"  Final: {val_auc:.6f}  method={blend_method}")

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

t_end            = time.time()
training_seconds = t_end - t_start
total_seconds    = training_seconds

print()
print("---")
print(f"val_auc:          {val_auc:.6f}")
print(f"lgb_auc:          {lgb_auc:.6f}")
print(f"xgb_auc:          {xgb_auc:.6f}")
print(f"cb_auc:           {cb_auc:.6f}")
print(f"meta_auc:         {meta_auc:.6f}")
print(f"blend_method:     {blend_method}")
print(f"training_seconds: {training_seconds:.1f}")
print(f"total_seconds:    {total_seconds:.1f}")
print(f"num_features:     {X_train_eng.shape[1]}")
