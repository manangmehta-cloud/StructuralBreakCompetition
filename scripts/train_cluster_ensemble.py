"""
Cluster-Based Ensemble: Learn optimal GRU/GBDT weights per cluster.

Approach:
1. Define clusters based on volatility, distributional distance, etc.
2. For each cluster, learn optimal weights between GRU and GBDT
3. At inference, compute soft cluster memberships and blend predictions

This allows the ensemble to use GRU more where it excels (low volatility, 
subtle breaks) and GBDT more where it excels (obvious distributional shifts).
"""
import os
import sys
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from scipy.optimize import minimize

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(base_dir, 'submission'))

from features import extract_features_with_contagion


# =========================================
# GRU Model Definition (must match training)
# =========================================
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
            except:
                continue
        self.X_pairs = torch.tensor(np.array(self.X_pairs, dtype=np.float32))
        self.valid_ids = np.array(self.valid_ids)

    def _pad(self, seq, is_pre):
        if len(seq) > self.max_len:
            return seq[-self.max_len:] if is_pre else seq[:self.max_len]
        return np.pad(seq, (self.max_len - len(seq), 0), mode='constant')

    def __len__(self):
        return len(self.X_pairs)

    def __getitem__(self, idx):
        return self.X_pairs[idx][0], self.X_pairs[idx][1]


def compute_soft_cluster_membership(X_feat):
    """
    Compute soft cluster memberships based on feature values.
    Returns probabilities for each cluster category.
    """
    memberships = {}
    
    # Volatility (smooth sigmoid transition)
    cv = X_feat['global_cv'].values
    cv_median = np.median(cv)
    cv_std = np.std(cv) + 1e-6
    memberships['high_vol'] = 1 / (1 + np.exp(-(cv - cv_median) / cv_std))
    memberships['low_vol'] = 1 - memberships['high_vol']
    
    # Distributional distance
    wass = X_feat['wasserstein'].values
    wass_median = np.median(wass)
    wass_std = np.std(wass) + 1e-6
    memberships['high_dist'] = 1 / (1 + np.exp(-(wass - wass_median) / wass_std))
    memberships['low_dist'] = 1 - memberships['high_dist']
    
    # Structural break strength
    chow = X_feat['chow_stat'].values
    chow_median = np.median(chow)
    chow_std = np.std(chow) + 1e-6
    memberships['strong_break'] = 1 / (1 + np.exp(-(chow - chow_median) / chow_std))
    memberships['weak_break'] = 1 - memberships['strong_break']
    
    return pd.DataFrame(memberships, index=X_feat.index)


def learn_cluster_weights(gbdt_preds, gru_preds, y, memberships):
    """
    Learn optimal weights for GRU vs GBDT for each cluster characteristic.
    
    Model: weight_gru = base + coef_high_vol * high_vol + coef_low_dist * low_dist + ...
    """
    def objective(params):
        base_gru = params[0]  # Base GRU weight
        coef_low_vol = params[1]  # Bonus GRU weight for low volatility
        coef_low_dist = params[2]  # Bonus GRU weight for low distributional distance
        coef_weak_break = params[3]  # Bonus GRU weight for weak breaks
        
        # Compute per-sample GRU weight
        gru_weight = (
            base_gru + 
            coef_low_vol * memberships['low_vol'].values +
            coef_low_dist * memberships['low_dist'].values +
            coef_weak_break * memberships['weak_break'].values
        )
        gru_weight = np.clip(gru_weight, 0.1, 0.9)  # Ensure reasonable bounds
        gbdt_weight = 1 - gru_weight
        
        # Compute blended predictions
        blended = gru_weight * gru_preds + gbdt_weight * gbdt_preds
        
        # Maximize AUC (minimize negative AUC)
        try:
            auc = roc_auc_score(y, blended)
            return -auc  # Minimize negative AUC
        except:
            return 1.0  # Worst case
    
    # Optimize
    from scipy.optimize import minimize
    result = minimize(
        objective,
        x0=[0.4, 0.1, 0.1, 0.1],  # Initial: 40% GRU base, +10% for each "GRU-favorable" cluster
        method='L-BFGS-B',
        bounds=[(0.2, 0.8), (-0.3, 0.3), (-0.3, 0.3), (-0.3, 0.3)]
    )
    
    return {
        'base_gru': result.x[0],
        'coef_low_vol': result.x[1],
        'coef_low_dist': result.x[2],
        'coef_weak_break': result.x[3],
        'optimal_auc': -result.fun
    }


def train_cluster_ensemble():
    print("=== Training Cluster-Based Ensemble ===\n")
    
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
    
    print(f"Dataset: {len(common_ids)} samples, {X_feat.shape[1]} features\n")
    
    # =========================================
    # Get GBDT predictions (OOF)
    # =========================================
    print("Loading GBDT models...")
    model_dir = os.path.join(base_dir, "submission")
    
    lgb_models = joblib.load(os.path.join(model_dir, "lgb_models.joblib"))
    xgb_models = joblib.load(os.path.join(model_dir, "xgb_models.joblib"))
    
    kf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    gbdt_oof = np.zeros(len(X_feat))
    
    for fold, (_, val_idx) in enumerate(kf.split(X_feat, y)):
        lgb_pred = lgb_models[fold].predict_proba(X_feat.iloc[val_idx])[:, 1]
        xgb_pred = xgb_models[fold].predict_proba(X_feat.iloc[val_idx])[:, 1]
        gbdt_oof[val_idx] = (lgb_pred + xgb_pred) / 2
    
    gbdt_auc = roc_auc_score(y, gbdt_oof)
    print(f"  GBDT OOF AUC: {gbdt_auc:.4f}")
    
    # =========================================
    # Get GRU predictions
    # =========================================
    print("Loading GRU models...")
    device = torch.device("cpu")
    ds = TimeSeriesPairDataset(X_train, max_len=100)
    loader = DataLoader(ds, batch_size=256, shuffle=False)
    
    gru_preds_all = []
    for fold in range(5):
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
    
    gru_avg = np.mean(gru_preds_all, axis=0)
    gru_series = pd.Series(gru_avg, index=ds.valid_ids)
    gru_oof = gru_series.reindex(common_ids, fill_value=0.5).values
    
    gru_auc = roc_auc_score(y, gru_oof)
    print(f"  GRU OOF AUC: {gru_auc:.4f}")
    
    # =========================================
    # Compute cluster memberships
    # =========================================
    print("\nComputing soft cluster memberships...")
    memberships = compute_soft_cluster_membership(X_feat)
    
    # =========================================
    # Learn optimal cluster weights
    # =========================================
    print("\nLearning optimal cluster weights...")
    weights = learn_cluster_weights(gbdt_oof, gru_oof, y, memberships)
    
    print(f"\n=== Optimal Weights ===")
    print(f"  Base GRU weight: {weights['base_gru']:.3f}")
    print(f"  Low Volatility bonus: +{weights['coef_low_vol']:.3f}")
    print(f"  Low Dist. Distance bonus: +{weights['coef_low_dist']:.3f}")
    print(f"  Weak Break bonus: +{weights['coef_weak_break']:.3f}")
    print(f"\n  Optimal Ensemble AUC: {weights['optimal_auc']:.4f}")
    
    # Compare with simple average
    simple_avg = (gbdt_oof + gru_oof) / 2
    simple_auc = roc_auc_score(y, simple_avg)
    print(f"  Simple Average AUC: {simple_auc:.4f}")
    print(f"  Improvement: +{(weights['optimal_auc'] - simple_auc)*100:.2f}%")
    
    # =========================================
    # Save weights
    # =========================================
    weights_path = os.path.join(model_dir, "cluster_ensemble_weights.joblib")
    joblib.dump(weights, weights_path)
    print(f"\nSaved weights to: {weights_path}")
    
    return weights


if __name__ == "__main__":
    train_cluster_ensemble()
