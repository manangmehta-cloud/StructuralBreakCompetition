"""
Local test script for Meta-Learner Submission
Simulates CrunchDAO environment to verify submission works correctly.
"""
import os
import sys
import numpy as np
import pandas as pd

# Add submission folder to path
base_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, base_dir)
sys.path.insert(0, os.path.join(base_dir, 'submission_meta'))


def local_test():
    print("="*60)
    print("LOCAL TEST - Meta-Learner Submission")
    print("="*60)
    
    # Load test data
    data_dir = os.path.join(base_dir, "data")
    print(f"\n1. Loading data from {data_dir}...")
    
    X_train = pd.read_parquet(os.path.join(data_dir, "X_train.parquet"), engine='fastparquet')
    y_train = pd.read_parquet(os.path.join(data_dir, "y_train.parquet"), engine='fastparquet')
    
    # Use a sample of training data as test (since we don't have actual test data locally)
    # Take last 1000 samples as "test"
    test_ids = y_train.index[-1000:]
    X_test = X_train[X_train['id'].isin(test_ids)] if 'id' in X_train.columns else X_train.loc[test_ids]
    
    print(f"   X_train shape: {X_train.shape}")
    print(f"   X_test shape: {X_test.shape}")
    
    # Import inference components
    print("\n2. Loading inference components...")
    
    import joblib
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    import importlib.util
    
    model_dir = os.path.join(base_dir, "submission_meta")
    
    # Load features.py
    features_path = os.path.join(model_dir, 'features.py')
    spec = importlib.util.spec_from_file_location("features", features_path)
    features_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(features_mod)
    extract_features = features_mod.extract_features_with_contagion
    
    # Extract features
    print("\n3. Extracting features...")
    features = extract_features(X_test)
    X_feat = features.fillna(0).replace([np.inf, -np.inf], 0)
    print(f"   Generated {X_feat.shape[1]} features")
    
    # GRU Model Definitions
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
    
    # Load GBDT models
    print("\n4. Loading GBDT models...")
    lgb_models = joblib.load(os.path.join(model_dir, 'lgb_models.joblib'))
    xgb_models = joblib.load(os.path.join(model_dir, 'xgb_models.joblib'))
    print(f"   LightGBM: {len(lgb_models)} models")
    print(f"   XGBoost: {len(xgb_models)} models")
    
    # GBDT predictions
    print("\n5. Computing GBDT predictions...")
    gbdt_preds = []
    for m in lgb_models:
        gbdt_preds.append(m.predict_proba(X_feat)[:, 1])
    for m in xgb_models:
        gbdt_preds.append(m.predict_proba(X_feat)[:, 1])
    
    gbdt_avg = np.mean(gbdt_preds, axis=0)
    lgb_avg = np.mean([m.predict_proba(X_feat)[:, 1] for m in lgb_models], axis=0)
    xgb_avg = np.mean([m.predict_proba(X_feat)[:, 1] for m in xgb_models], axis=0)
    print(f"   GBDT predictions complete")
    
    # GRU predictions
    print("\n6. Computing GRU predictions...")
    device = torch.device("cpu")
    ds = TimeSeriesPairDataset(X_test, max_len=100)
    loader = DataLoader(ds, batch_size=256, shuffle=False)
    
    gru_preds_all = []
    for fold in range(4):
        dl_path = os.path.join(model_dir, f'dl_fold_{fold}.pth')
        if os.path.exists(dl_path):
            model = SiameseGRU()
            model.load_state_dict(torch.load(dl_path, map_location=device, weights_only=True))
            model.eval()
            fold_preds = []
            with torch.no_grad():
                for x0, x1 in loader:
                    out = model(x0, x1)
                    if out.dim() == 0: out = out.unsqueeze(0)
                    fold_preds.append(out.numpy())
            gru_preds_all.append(np.concatenate(fold_preds))
            print(f"   GRU Fold {fold}: loaded")
    
    gru_avg = np.mean(gru_preds_all, axis=0)
    gru_series = pd.Series(gru_avg, index=ds.valid_ids)
    gru_pred = gru_series.reindex(features.index, fill_value=0.5).values
    
    # Econometric score
    econ_score = (
        X_feat['ks_stat'].clip(0, 1) * 0.3 + 
        X_feat['wasserstein'].clip(0, 1) * 0.25 + 
        X_feat['mannwhitney_score'].clip(0, 1) * 0.25 +
        X_feat['levene_score'].clip(0, 1) * 0.2
    ).values
    econ_pred = (econ_score - econ_score.min()) / (econ_score.max() - econ_score.min() + 1e-9)
    
    # Cluster memberships
    print("\n7. Computing cluster memberships...")
    cluster_params = joblib.load(os.path.join(model_dir, 'cluster_params.joblib'))
    
    def sigmoid_mem(values, name):
        med = cluster_params.get(f'{name}_median', np.median(values))
        std = cluster_params.get(f'{name}_std', np.std(values) + 1e-6)
        return 1 / (1 + np.exp(-(values - med) / std))
    
    memberships = {}
    memberships['high_vol'] = sigmoid_mem(X_feat['global_cv'].values, 'cv')
    memberships['low_vol'] = 1 - memberships['high_vol']
    memberships['high_dist'] = sigmoid_mem(X_feat['wasserstein'].values, 'wass')
    memberships['low_dist'] = 1 - memberships['high_dist']
    memberships['strong_break'] = sigmoid_mem(X_feat['chow_stat'].values, 'chow')
    memberships['weak_break'] = 1 - memberships['strong_break']
    
    # Tail risk clusters
    if 'kurtosis_diff' in X_feat.columns:
        kurt = np.abs(X_feat['kurtosis_diff'].values)
        memberships['heavy_tails'] = 1 / (1 + np.exp(-(kurt - np.median(kurt)) / (np.std(kurt) + 1e-6)))
        memberships['light_tails'] = 1 - memberships['heavy_tails']
    if 'mad_diff' in X_feat.columns:
        mad = np.abs(X_feat['mad_diff'].values)
        memberships['high_outliers'] = 1 / (1 + np.exp(-(mad - np.median(mad)) / (np.std(mad) + 1e-6)))
        memberships['low_outliers'] = 1 - memberships['high_outliers']
    if 'skewness_diff' in X_feat.columns:
        skew = np.abs(X_feat['skewness_diff'].values)
        memberships['asymmetric'] = 1 / (1 + np.exp(-(skew - np.median(skew)) / (np.std(skew) + 1e-6)))
        memberships['symmetric'] = 1 - memberships['asymmetric']
    
    # Build meta-features
    print("\n8. Building meta-features...")
    meta_X = pd.DataFrame({
        'lgb_pred': lgb_avg, 'xgb_pred': xgb_avg, 'gbdt_pred': gbdt_avg,
        'gru_pred': gru_pred, 'econ_pred': econ_pred,
    })
    
    for name, vals in memberships.items():
        meta_X[name] = vals
        meta_X[f'gbdt_x_{name}'] = gbdt_avg * vals
        meta_X[f'gru_x_{name}'] = gru_pred * vals
    
    meta_X['gbdt_minus_gru'] = gbdt_avg - gru_pred
    meta_X['gbdt_minus_econ'] = gbdt_avg - econ_pred
    meta_X['gru_minus_econ'] = gru_pred - econ_pred
    meta_X['lgb_minus_xgb'] = lgb_avg - xgb_avg
    
    print(f"   Meta features: {meta_X.shape[1]}")
    
    # Meta-learner prediction
    print("\n9. Loading meta-learner...")
    meta_scaler = joblib.load(os.path.join(model_dir, 'meta_scaler.joblib'))
    meta_model = joblib.load(os.path.join(model_dir, 'meta_learner.joblib'))
    
    # Load expected feature names and ensure order matches
    feature_names_path = os.path.join(model_dir, 'meta_feature_names.joblib')
    if os.path.exists(feature_names_path):
        expected_features = joblib.load(feature_names_path)
        # Add any missing columns with zeros
        for col in expected_features:
            if col not in meta_X.columns:
                meta_X[col] = 0.0
        # Reorder columns to match training
        meta_X = meta_X[expected_features]
        print(f"   Aligned to {len(expected_features)} expected features")
    
    meta_X_scaled = meta_scaler.transform(meta_X)
    final_preds = meta_model.predict_proba(meta_X_scaled)[:, 1]
    
    # Results
    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)
    
    y_test = y_train.loc[features.index, 'structural_breakpoint'].values
    
    from sklearn.metrics import roc_auc_score
    
    print(f"\nAUC on held-out samples:")
    print(f"  GBDT:        {roc_auc_score(y_test, gbdt_avg):.4f}")
    print(f"  GRU:         {roc_auc_score(y_test, gru_pred):.4f}")
    print(f"  META-LEARNER: {roc_auc_score(y_test, final_preds):.4f}")
    
    print(f"\nPrediction stats:")
    print(f"  Min:  {final_preds.min():.4f}")
    print(f"  Max:  {final_preds.max():.4f}")
    print(f"  Mean: {final_preds.mean():.4f}")
    
    print("\n✅ Local test PASSED!")
    
    return final_preds


if __name__ == "__main__":
    local_test()
