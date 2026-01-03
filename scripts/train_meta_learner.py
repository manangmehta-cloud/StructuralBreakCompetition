"""
Meta-Learner Stacking Ensemble

Approach:
1. Get OOF predictions from GBDT (LightGBM + XGBoost)
2. Get OOF predictions from GRU (using saved predictions if available)
3. Compute cluster features (soft memberships)
4. Train Logistic Regression meta-learner with:
   - Base predictions: gbdt_pred, gru_pred
   - Cluster features: low_vol, low_dist, weak_break
   - Interaction features: gbdt*low_vol, gru*low_vol, etc.
"""
import os
import sys
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from catboost import CatBoostClassifier

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(base_dir, 'submission'))

from features import extract_features_with_contagion


def compute_soft_cluster_membership(X_feat, cluster_params=None):
    """
    Compute soft cluster memberships using sigmoid transitions.
    
    Args:
        X_feat: Feature DataFrame
        cluster_params: Dict of saved thresholds (for inference). If None, compute from data.
        
    Returns:
        memberships: DataFrame of cluster memberships
        cluster_params: Dict of thresholds (only returned if cluster_params was None)
    """
    memberships = pd.DataFrame(index=X_feat.index)
    is_training = cluster_params is None
    
    if is_training:
        cluster_params = {}
    
    # Define all cluster configurations: (feature_col, transform_func, high_name, low_name, param_prefix)
    cluster_configs = [
        ('global_cv', lambda x: x, 'high_vol', 'low_vol', 'cv'),
        ('wasserstein', lambda x: x, 'high_dist', 'low_dist', 'wass'),
        ('chow_stat', lambda x: x, 'strong_break', 'weak_break', 'chow'),
        ('kurtosis_diff', lambda x: np.abs(x), 'heavy_tails', 'light_tails', 'kurt'),
        ('mad_diff', lambda x: np.abs(x), 'high_outliers', 'low_outliers', 'mad'),
        ('skewness_diff', lambda x: np.abs(x), 'asymmetric', 'symmetric', 'skew'),
        ('quantile_range_95_5', lambda x: x, 'wide_tails', 'narrow_tails', 'qrange'),
    ]
    
    for col, transform, high_name, low_name, prefix in cluster_configs:
        if col in X_feat.columns:
            values = transform(X_feat[col].values)
            
            if is_training:
                # Compute and save thresholds
                med = np.median(values)
                std = np.std(values) + 1e-6
                cluster_params[f'{prefix}_median'] = med
                cluster_params[f'{prefix}_std'] = std
            else:
                # Use saved thresholds
                med = cluster_params.get(f'{prefix}_median', np.median(values))
                std = cluster_params.get(f'{prefix}_std', np.std(values) + 1e-6)
            
            memberships[high_name] = 1 / (1 + np.exp(-(values - med) / std))
            memberships[low_name] = 1 - memberships[high_name]
        else:
            # Feature missing - create neutral memberships (0.5)
            memberships[high_name] = 0.5
            memberships[low_name] = 0.5
    
    if is_training:
        return memberships, cluster_params
    else:
        return memberships


def train_meta_learner():
    print("=== Training Meta-Learner Stacking Ensemble ===\n")
    
    # Load data
    data_dir = os.path.join(base_dir, "data")
    X_train = pd.read_parquet(os.path.join(data_dir, "X_train.parquet"), engine='fastparquet')
    y_train = pd.read_parquet(os.path.join(data_dir, "y_train.parquet"), engine='fastparquet')
    
    print("Extracting features...")
    features = extract_features_with_contagion(X_train)
    
    # Align
    common_ids = features.index.intersection(y_train.index)
    X_feat = features.loc[common_ids].fillna(0).replace([np.inf, -np.inf], 0)
    y = y_train.loc[common_ids, 'structural_breakpoint'].astype(int).values
    
    print(f"Dataset: {len(common_ids)} samples\n")
    
    # =========================================
    # 1. Get GBDT OOF predictions
    # =========================================
    print("Computing GBDT OOF predictions...")
    model_dir = os.path.join(base_dir, "submission")
    
    lgb_models = joblib.load(os.path.join(model_dir, "lgb_models.joblib"))
    xgb_models = joblib.load(os.path.join(model_dir, "xgb_models.joblib"))
    cb_models = joblib.load(os.path.join(model_dir, "cb_models.joblib"))
    
    kf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    lgb_oof = np.zeros(len(X_feat))
    xgb_oof = np.zeros(len(X_feat))
    cb_oof = np.zeros(len(X_feat))
    
    for fold, (_, val_idx) in enumerate(kf.split(X_feat, y)):
        lgb_oof[val_idx] = lgb_models[fold].predict_proba(X_feat.iloc[val_idx])[:, 1]
        xgb_oof[val_idx] = xgb_models[fold].predict_proba(X_feat.iloc[val_idx])[:, 1]
        cb_oof[val_idx] = cb_models[fold].predict_proba(X_feat.iloc[val_idx])[:, 1]
    
    gbdt_oof = (lgb_oof + xgb_oof + cb_oof) / 3  # Include all 3 GBDT models!
    print(f"  LightGBM OOF AUC: {roc_auc_score(y, lgb_oof):.4f}")
    print(f"  XGBoost OOF AUC: {roc_auc_score(y, xgb_oof):.4f}")
    print(f"  CatBoost OOF AUC: {roc_auc_score(y, cb_oof):.4f}")
    print(f"  GBDT Avg OOF AUC: {roc_auc_score(y, gbdt_oof):.4f}")
    
    # =========================================
    # 2. Get GRU OOF predictions
    # =========================================
    print("\nComputing GRU predictions...")
    
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    
    class Attention(nn.Module):
        def __init__(self, hidden_dim):
            super().__init__()
            self.attn = nn.Linear(hidden_dim, 1)
        def forward(self, encoder_outputs):
            attn_weights = torch.softmax(self.attn(encoder_outputs), dim=1)
            return torch.sum(attn_weights * encoder_outputs, dim=1)

    class SiameseGRU(nn.Module):
        def __init__(self, input_dim=1, hidden_dim=64, dropout=0.3):
            super().__init__()
            self.encoder = nn.GRU(input_dim, hidden_dim, batch_first=True, 
                                  bidirectional=True, num_layers=2, dropout=dropout)
            self.attention = Attention(hidden_dim * 2)
            self.ln = nn.LayerNorm(hidden_dim * 2)
            self.fc = nn.Sequential(
                nn.Linear(hidden_dim * 2 * 4, 64), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1), nn.Sigmoid()
            )
        def forward_one(self, x):
            x = x.unsqueeze(-1)
            outputs, _ = self.encoder(x)
            return self.ln(self.attention(outputs))
        def forward(self, x0, x1):
            emb0, emb1 = self.forward_one(x0), self.forward_one(x1)
            combined = torch.cat([emb0, emb1, torch.abs(emb0 - emb1), emb0 * emb1], dim=1)
            return self.fc(combined).squeeze()

    class TimeSeriesPairDataset(Dataset):
        def __init__(self, X_df, max_len=100):
            self.max_len = max_len
            grouper = X_df.groupby('id') if 'id' in X_df.columns else X_df.groupby(level='id')
            self.ids = X_df['id'].unique() if 'id' in X_df.columns else X_df.index.get_level_values('id').unique()
            self.X_pairs, self.valid_ids = [], []
            for uid in self.ids:
                try:
                    group = grouper.get_group(uid)
                    v0 = group.loc[group['period'] == 0, 'value'].values
                    v1 = group.loc[group['period'] == 1, 'value'].values
                    if len(v0) > 0 and len(v1) > 0:
                        combined = np.concatenate([v0, v1])
                        mean, std = np.mean(combined), np.std(combined) + 1e-6
                        v0, v1 = (v0 - mean) / std, (v1 - mean) / std
                    s0 = self._pad(v0, True)
                    s1 = self._pad(v1, False)
                    self.X_pairs.append(np.stack([s0, s1]))
                    self.valid_ids.append(uid)
                except: continue
            self.X_pairs = torch.tensor(np.array(self.X_pairs, dtype=np.float32))
            self.valid_ids = np.array(self.valid_ids)
        def _pad(self, seq, is_pre):
            if len(seq) > self.max_len:
                return seq[-self.max_len:] if is_pre else seq[:self.max_len]
            return np.pad(seq, (self.max_len - len(seq), 0), mode='constant')
        def __len__(self): return len(self.X_pairs)
        def __getitem__(self, idx): return self.X_pairs[idx][0], self.X_pairs[idx][1]

    device = torch.device("cpu")
    ds = TimeSeriesPairDataset(X_train, max_len=100)
    loader = DataLoader(ds, batch_size=256, shuffle=False)
    
    # Try to load pre-computed OOF predictions first
    oof_csv_path = os.path.join(model_dir, 'gru_oof_predictions.csv')
    if os.path.exists(oof_csv_path):
         print(f"  Loading pre-computed GRU OOF predictions from {oof_csv_path}")
         gru_oof_df = pd.read_csv(oof_csv_path)
         
         # Handle both column 'id' and potential index issues
         if 'id' in gru_oof_df.columns:
             gru_series = gru_oof_df.set_index('id')['gru_oof_pred']
         else:
             gru_series = gru_oof_df['gru_oof_pred']
             
         gru_oof = gru_series.reindex(common_ids, fill_value=0.5).values
         # Use provided targets to check AUC (sanity check)
         if 'target' in gru_oof_df.columns:
             check_auc = roc_auc_score(gru_oof_df['target'], gru_oof_df['gru_oof_pred'])
             print(f"  GRU OOF (File Check) AUC: {check_auc:.4f}")
         
         print(f"  GRU OOF (Aligned) AUC: {roc_auc_score(y, gru_oof):.4f}")
         
    else:
        print("  WARNING: using potentially LEAKY averaging of loaded models (no OOF CSV found)")
        gru_preds_all = []
        # Dynamic fold loading: check for up to 10 folds
        found_folds = 0
        for fold in range(10):  
            dl_path = os.path.join(model_dir, f'dl_fold_{fold}.pth')
            if os.path.exists(dl_path):
                model = SiameseGRU()
                try:
                    state_dict = torch.load(dl_path, map_location=device, weights_only=True)
                    model.load_state_dict(state_dict)
                    model.eval()
                except Exception as e:
                    print(f"  GRU Fold {fold}: Failed to load ({e}). Skipping.")
                    continue
                fold_preds = []
                with torch.no_grad():
                    for x0, x1 in loader:
                        out = model(x0, x1)
                        if out.dim() == 0: out = out.unsqueeze(0)
                        fold_preds.append(out.numpy())
                gru_preds_all.append(np.concatenate(fold_preds))
                found_folds += 1
                print(f"  GRU Fold {fold}: loaded")
        
        if found_folds == 0:
            print("  WARNING: No GRU models found. Using neutral predictions (0.5).")
            gru_avg = np.full(len(ds), 0.5)
        else:
            print(f"  Found {found_folds} GRU models.")
            gru_avg = np.mean(gru_preds_all, axis=0)
        gru_series = pd.Series(gru_avg, index=ds.valid_ids)
        gru_oof = gru_series.reindex(common_ids, fill_value=0.5).values
        print(f"  GRU OOF AUC: {roc_auc_score(y, gru_oof):.4f}")
    
    # Also compute econometric as additional signal
    econ_score = (
        X_feat['ks_stat'].clip(0, 1) * 0.3 + 
        X_feat['wasserstein'].clip(0, 1) * 0.25 + 
        X_feat['mannwhitney_score'].clip(0, 1) * 0.25 +
        X_feat['levene_score'].clip(0, 1) * 0.2
    ).values
    econ_oof = (econ_score - econ_score.min()) / (econ_score.max() - econ_score.min() + 1e-9)
    print(f"  Econometric Score AUC: {roc_auc_score(y, econ_oof):.4f}")
    
    # =========================================
    # 3. Compute cluster features
    # =========================================
    print("\nComputing cluster features...")
    memberships, cluster_params = compute_soft_cluster_membership(X_feat)
    print(f"  Saved thresholds for {len(cluster_params)} cluster parameters")
    
    # =========================================
    # 4. Build meta-learner feature matrix
    # =========================================
    print("\nBuilding meta-learner feature matrix...")
    
    meta_X = pd.DataFrame({
        # Base predictions
        'lgb_pred': lgb_oof,
        'xgb_pred': xgb_oof,
        'gbdt_pred': gbdt_oof,
        'gru_pred': gru_oof,
        'econ_pred': econ_oof,
        
        # Cluster memberships
        'low_vol': memberships['low_vol'].values,
        'high_vol': memberships['high_vol'].values,
        'low_dist': memberships['low_dist'].values,
        'high_dist': memberships['high_dist'].values,
        'weak_break': memberships['weak_break'].values,
        'strong_break': memberships['strong_break'].values,
        
        # Interactions: GBDT * cluster
        'gbdt_x_low_vol': gbdt_oof * memberships['low_vol'].values,
        'gbdt_x_high_vol': gbdt_oof * memberships['high_vol'].values,
        'gbdt_x_low_dist': gbdt_oof * memberships['low_dist'].values,
        'gbdt_x_high_dist': gbdt_oof * memberships['high_dist'].values,
        
        # Interactions: GRU * cluster (GRU excels on subtle breaks)
        'gru_x_low_vol': gru_oof * memberships['low_vol'].values,
        'gru_x_high_vol': gru_oof * memberships['high_vol'].values,
        'gru_x_low_dist': gru_oof * memberships['low_dist'].values,
        'gru_x_high_dist': gru_oof * memberships['high_dist'].values,
        'gru_x_weak_break': gru_oof * memberships['weak_break'].values,
        'gru_x_strong_break': gru_oof * memberships['strong_break'].values,
        
        # Difference/ratio features
        'gbdt_minus_gru': gbdt_oof - gru_oof,
        'gbdt_minus_econ': gbdt_oof - econ_oof,
        'gru_minus_econ': gru_oof - econ_oof,
        'lgb_minus_xgb': lgb_oof - xgb_oof,
    })
    
    # Add tail risk cluster features dynamically
    tail_risk_clusters = ['heavy_tails', 'light_tails', 'wide_tails', 'narrow_tails', 
                         'high_outliers', 'low_outliers', 'heavy_evt', 'light_evt',
                         'asymmetric', 'symmetric']
    
    for clust in tail_risk_clusters:
        if clust in memberships.columns:
            meta_X[clust] = memberships[clust].values
            # Add interactions with model predictions
            meta_X[f'gbdt_x_{clust}'] = gbdt_oof * memberships[clust].values
            meta_X[f'gru_x_{clust}'] = gru_oof * memberships[clust].values
    
    # Add hard categorical cluster labels for CatBoost
    meta_X['cat_volatility'] = np.where(memberships['low_vol'].values > 0.5, 'low_vol', 'high_vol')
    meta_X['cat_distance'] = np.where(memberships['low_dist'].values > 0.5, 'low_dist', 'high_dist')
    meta_X['cat_break'] = np.where(memberships['weak_break'].values > 0.5, 'weak_break', 'strong_break')
    
    # Multi-way categorical combining volatility and distance
    meta_X['cat_vol_dist'] = meta_X['cat_volatility'] + '_' + meta_X['cat_distance']
    
    # Identify categorical columns for CatBoost
    cat_features = ['cat_volatility', 'cat_distance', 'cat_break', 'cat_vol_dist']
    cat_feature_indices = [meta_X.columns.get_loc(c) for c in cat_features]
    
    print(f"  Meta features: {meta_X.shape[1]} ({len(cat_features)} categorical)")
    
    # =========================================
    # 5. Train meta-learners
    # =========================================
    print("\nTraining meta-learners...")
    
    # Separate numeric vs categorical for difference models
    # LR and standard LGB use soft memberships (numeric), so we exclude hard categorical strings
    numeric_cols = [c for c in meta_X.columns if c not in cat_features]
    meta_X_numeric = meta_X[numeric_cols]
    
    scaler = StandardScaler()
    meta_X_scaled = scaler.fit_transform(meta_X_numeric)
    
    # 5a. Logistic Regression (uses scaled numeric features)
    print("\n  (A) Logistic Regression...")
    lr_model = LogisticRegression(penalty='l2', C=1.0, solver='lbfgs', max_iter=1000, random_state=42)
    lr_oof = cross_val_predict(lr_model, meta_X_scaled, y, cv=5, method='predict_proba')[:, 1]
    lr_auc = roc_auc_score(y, lr_oof)
    print(f"      OOF AUC: {lr_auc:.4f}")
    
    # 5b. LightGBM Meta-Learner
    print("\n  (B) LightGBM Meta-Learner...")
    import lightgbm as lgb_pkg
    
    lgb_meta_oof = np.zeros(len(y))
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    lgb_meta_models = []
    
    # Use numeric features for standard LightGBM (it prefers numeric/soft memberships anyway)
    X_lgb = meta_X_numeric
    
    for fold, (tr_idx, val_idx) in enumerate(kf.split(X_lgb, y)):
        X_tr, X_val = X_lgb.values[tr_idx], X_lgb.values[val_idx]
        y_tr, y_val = y[tr_idx], y[val_idx]
        
        lgb_meta = lgb_pkg.LGBMClassifier(
            n_estimators=100,
            max_depth=3,  # Shallow to prevent overfitting
            learning_rate=0.1,
            num_leaves=8,
            min_child_samples=50,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbose=-1
        )
        lgb_meta.fit(X_tr, y_tr, eval_set=[(X_val, y_val)])
        lgb_meta_oof[val_idx] = lgb_meta.predict_proba(X_val)[:, 1]
        lgb_meta_models.append(lgb_meta)
    
    lgb_meta_auc = roc_auc_score(y, lgb_meta_oof)
    print(f"      OOF AUC: {lgb_meta_auc:.4f}")
    
    # 5c. CatBoost Meta-Learner (native categorical handling)
    print("\n  (C) CatBoost Meta-Learner...")
    
    cb_meta_oof = np.zeros(len(y))
    cb_meta_models = []
    
    for fold, (tr_idx, val_idx) in enumerate(kf.split(meta_X, y)):
        X_tr, X_val = meta_X.iloc[tr_idx], meta_X.iloc[val_idx]
        y_tr, y_val = y[tr_idx], y[val_idx]
        
        cb_meta = CatBoostClassifier(
            iterations=100,  # Reduced from 200 to prevent overfitting
            depth=3,  # Reduced from 4 - shallower trees generalize better
            learning_rate=0.03,  # Reduced from 0.05 for smoother learning
            l2_leaf_reg=10.0,  # Increased from 3.0 for stronger regularization
            random_strength=2.0,  # Add randomness to reduce overfitting
            bagging_temperature=1.0,  # Bayesian bootstrap for regularization
            random_seed=42,
            verbose=False,
            cat_features=cat_features,  # Native categorical handling
            one_hot_max_size=10,  # Use target encoding for higher cardinality
        )
        cb_meta.fit(X_tr, y_tr, eval_set=(X_val, y_val), early_stopping_rounds=20)  # Earlier stopping
        cb_meta_oof[val_idx] = cb_meta.predict_proba(X_val)[:, 1]
        cb_meta_models.append(cb_meta)
    
    cb_meta_auc = roc_auc_score(y, cb_meta_oof)
    print(f"      OOF AUC: {cb_meta_auc:.4f}")
    
    print(f"\n=== Results ===")
    print(f"  LightGBM (base) OOF AUC:   {roc_auc_score(y, lgb_oof):.4f}")
    print(f"  XGBoost (base) OOF AUC:    {roc_auc_score(y, xgb_oof):.4f}")
    print(f"  GBDT Avg OOF AUC:          {roc_auc_score(y, gbdt_oof):.4f}")
    print(f"  GRU OOF AUC:               {roc_auc_score(y, gru_oof):.4f}")
    print(f"  Econometric OOF AUC:       {roc_auc_score(y, econ_oof):.4f}")
    print(f"  META-LR OOF AUC:           {lr_auc:.4f}")
    print(f"  META-LGB OOF AUC:          {lgb_meta_auc:.4f}")
    print(f"  META-CB OOF AUC:           {cb_meta_auc:.4f}")
    
    # Find best meta-learner
    meta_results = {'LR': lr_auc, 'LGB': lgb_meta_auc, 'CB': cb_meta_auc}
    best_meta_name = max(meta_results, key=meta_results.get)
    best_meta_auc = meta_results[best_meta_name]
    improvement = (best_meta_auc - roc_auc_score(y, gbdt_oof)) * 100
    print(f"\n  Best Meta-Learner: {best_meta_name}")
    print(f"  Improvement over GBDT: {improvement:+.2f}%")
    
    # Train final models on all data
    lr_model.fit(meta_X_scaled, y)
    
    # Use best meta-learner approach
    if best_meta_name == 'CB':
        meta_model = cb_meta_models
        meta_model_type = 'catboost'
    elif best_meta_name == 'LGB':
        meta_model = lgb_meta_models
        meta_model_type = 'lightgbm'
    else:
        meta_model = lr_model
        meta_model_type = 'logistic'
    
    # Feature importance
    print("\nMeta-learner feature importance:")
    if meta_model_type == 'catboost':
        # Average importance across folds
        importances = np.mean([m.get_feature_importance() for m in cb_meta_models], axis=0)
        imp_df = pd.DataFrame({
            'feature': meta_X.columns,
            'importance': importances
        }).sort_values('importance', ascending=False)
        for _, row in imp_df.head(10).iterrows():
            print(f"  {row['feature']:<20}: {row['importance']:.2f}")
    elif meta_model_type == 'lightgbm':
        importances = np.mean([m.feature_importances_ for m in lgb_meta_models], axis=0)
        imp_df = pd.DataFrame({
            'feature': numeric_cols,
            'importance': importances
        }).sort_values('importance', ascending=False)
        for _, row in imp_df.head(10).iterrows():
            print(f"  {row['feature']:<20}: {row['importance']:.2f}")
    else:
        coef_df = pd.DataFrame({
            'feature': numeric_cols,
            'coef': meta_model.coef_[0]
        }).sort_values('coef', ascending=False)
        for _, row in coef_df.head(10).iterrows():
            print(f"  {row['feature']:<20}: {row['coef']:+.4f}")
    
    # =========================================
    # 6. Save meta-learner
    # =========================================
    joblib.dump(meta_model, os.path.join(model_dir, "meta_learner.joblib"))
    joblib.dump(scaler, os.path.join(model_dir, "meta_scaler.joblib"))
    joblib.dump(meta_model_type, os.path.join(model_dir, "meta_model_type.joblib"))
    
    # Save the feature names used by the winning model
    final_features = meta_X.columns if meta_model_type == 'catboost' else numeric_cols
    joblib.dump(final_features, os.path.join(model_dir, "meta_feature_names.joblib"))
    
    # Save cluster params for inference (already computed by compute_soft_cluster_membership)
    cluster_params['cat_features'] = cat_features  # Add categorical feature list
    joblib.dump(cluster_params, os.path.join(model_dir, "cluster_params.joblib"))
    print(f"  Saved {len(cluster_params)} cluster parameters")
    
    print(f"\nSaved {meta_model_type} meta-learner to {model_dir}")
    
    return best_meta_auc, best_meta_name


if __name__ == "__main__":
    train_meta_learner()
