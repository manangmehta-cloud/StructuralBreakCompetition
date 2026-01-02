"""
Compare model predictions by cluster - including GRU and GBDT models.
"""
import os
import sys
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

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
        context = torch.sum(attn_weights * encoder_outputs, dim=1)
        return context

class SiameseGRU(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=64, dropout=0.3):
        super(SiameseGRU, self).__init__()
        self.encoder = nn.GRU(input_dim, hidden_dim, batch_first=True, 
                              bidirectional=True, num_layers=2, dropout=dropout)
        self.attention = Attention(hidden_dim * 2)
        self.ln = nn.LayerNorm(hidden_dim * 2)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2 * 4, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
    def forward_one(self, x):
        x = x.unsqueeze(-1)
        outputs, _ = self.encoder(x)
        context = self.attention(outputs)
        return self.ln(context)
        
    def forward(self, x0, x1):
        emb0 = self.forward_one(x0)
        emb1 = self.forward_one(x1)
        diff = torch.abs(emb0 - emb1)
        prod = emb0 * emb1
        combined = torch.cat([emb0, emb1, diff, prod], dim=1)
        return self.fc(combined).squeeze()


class TimeSeriesPairDataset(Dataset):
    def __init__(self, X_df, max_len=100):
        self.max_len = max_len
        
        if 'id' in X_df.columns:
            grouper = X_df.groupby('id')
            self.ids = X_df['id'].unique()
        else:
            grouper = X_df.groupby(level='id')
            self.ids = X_df.index.get_level_values('id').unique()
            
        self.X_pairs = []
        self.valid_ids = []
        
        for uid in self.ids:
            try:
                group = grouper.get_group(uid)
                v0 = group.loc[group['period'] == 0, 'value'].values
                v1 = group.loc[group['period'] == 1, 'value'].values
                
                # Standardize jointly
                if len(v0) > 0 and len(v1) > 0:
                    combined = np.concatenate([v0, v1])
                    mean, std = np.mean(combined), np.std(combined) + 1e-6
                    v0, v1 = (v0 - mean) / std, (v1 - mean) / std

                s0 = self._pad_truncate(v0, is_pre=True)
                s1 = self._pad_truncate(v1, is_pre=False)
                
                self.X_pairs.append(np.stack([s0, s1]))
                self.valid_ids.append(uid)
                
            except KeyError:
                continue
                
        self.X_pairs = np.array(self.X_pairs, dtype=np.float32)
        self.X_pairs = torch.tensor(self.X_pairs)
        self.valid_ids = np.array(self.valid_ids)

    def _pad_truncate(self, seq, is_pre=True):
        if len(seq) > self.max_len:
            return seq[-self.max_len:] if is_pre else seq[:self.max_len]
        pad_len = self.max_len - len(seq)
        return np.pad(seq, (pad_len, 0), mode='constant')

    def __len__(self):
        return len(self.X_pairs)

    def __getitem__(self, idx):
        return self.X_pairs[idx][0], self.X_pairs[idx][1]


def analyze_model_clusters_with_gru():
    print("=== Model Performance by Cluster Analysis (with GRU) ===\n")
    
    # Load data
    data_dir = os.path.join(base_dir, "data")
    X_train = pd.read_parquet(os.path.join(data_dir, "X_train.parquet"), engine='fastparquet')
    y_train = pd.read_parquet(os.path.join(data_dir, "y_train.parquet"), engine='fastparquet')
    
    print("Extracting features...")
    features = extract_features_with_contagion(X_train)
    
    # Align
    common_ids = features.index.intersection(y_train.index)
    X_feat = features.loc[common_ids].fillna(0).replace([np.inf, -np.inf], 0)
    y = y_train.loc[common_ids, 'structural_breakpoint'].astype(int)
    
    print(f"Dataset: {len(common_ids)} samples\n")
    
    # =========================================
    # Define clusters
    # =========================================
    print("Creating clusters...")
    cv_median = X_feat['global_cv'].median()
    high_vol = X_feat['global_cv'] > cv_median
    
    wass_median = X_feat['wasserstein'].median()
    high_dist = X_feat['wasserstein'] > wass_median
    
    chow_median = X_feat['chow_stat'].median()
    strong_break = X_feat['chow_stat'] > chow_median
    
    clusters = {
        'Low Volatility': ~high_vol,
        'High Volatility': high_vol,
        'Low Distributional Distance': ~high_dist,
        'High Distributional Distance': high_dist,
        'Weak Structural Break': ~strong_break,
        'Strong Structural Break': strong_break,
    }
    
    # =========================================
    # Load predictions from models
    # =========================================
    print("\nLoading model predictions...")
    model_dir = os.path.join(base_dir, "submission")
    predictions = {}
    
    # GBDT Models
    lgb_path = os.path.join(model_dir, "lgb_models.joblib")
    xgb_path = os.path.join(model_dir, "xgb_models.joblib")
    
    if os.path.exists(lgb_path) and os.path.exists(xgb_path):
        lgb_models = joblib.load(lgb_path)
        xgb_models = joblib.load(xgb_path)
        
        kf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
        lgb_oof = np.zeros(len(X_feat))
        xgb_oof = np.zeros(len(X_feat))
        
        for fold, (_, val_idx) in enumerate(kf.split(X_feat, y)):
            lgb_oof[val_idx] = lgb_models[fold].predict_proba(X_feat.iloc[val_idx])[:, 1]
            xgb_oof[val_idx] = xgb_models[fold].predict_proba(X_feat.iloc[val_idx])[:, 1]
        
        predictions['LightGBM'] = lgb_oof
        predictions['XGBoost'] = xgb_oof
        predictions['GBDT_Avg'] = (lgb_oof + xgb_oof) / 2
        print(f"  GBDT: loaded LightGBM + XGBoost")
    
    # GRU Models
    device = torch.device("cpu")
    gru_preds_all = []
    
    print("  Loading GRU fold models...")
    ds = TimeSeriesPairDataset(X_train, max_len=100)
    loader = DataLoader(ds, batch_size=256, shuffle=False)
    
    for fold in range(5):
        dl_path = os.path.join(model_dir, f'dl_fold_{fold}.pth')
        if os.path.exists(dl_path):
            try:
                model = SiameseGRU(input_dim=1, hidden_dim=64, dropout=0.3)
                model.load_state_dict(torch.load(dl_path, map_location=device, weights_only=True))
                model.to(device)
                model.eval()
                
                fold_preds = []
                with torch.no_grad():
                    for x0, x1 in loader:
                        x0, x1 = x0.to(device), x1.to(device)
                        out = model(x0, x1)
                        if out.dim() == 0:
                            out = out.unsqueeze(0)
                        fold_preds.append(out.cpu().numpy())
                
                fold_preds = np.concatenate(fold_preds)
                gru_preds_all.append(fold_preds)
                print(f"    Fold {fold}: loaded ({len(fold_preds)} predictions)")
            except Exception as e:
                print(f"    Fold {fold}: error - {e}")
    
    if gru_preds_all:
        # Average across folds
        gru_avg = np.mean(gru_preds_all, axis=0)
        # Map to common_ids
        gru_series = pd.Series(gru_avg, index=ds.valid_ids)
        gru_aligned = gru_series.reindex(common_ids, fill_value=0.5).values
        predictions['GRU'] = gru_aligned
        print(f"  GRU: {len(gru_preds_all)} folds averaged")
    
    # Econometric scores
    econ_cols = ['ks_stat', 'wasserstein', 'mannwhitney_score']
    if all(c in X_feat.columns for c in econ_cols):
        econ_score = (X_feat['ks_stat'].clip(0, 1) * 0.4 + 
                     X_feat['wasserstein'].clip(0, 1) * 0.3 + 
                     X_feat['mannwhitney_score'].clip(0, 1) * 0.3)
        predictions['Econometric'] = econ_score.values
        print(f"  Econometric: computed")
    
    # =========================================
    # Analyze by cluster
    # =========================================
    print("\n" + "="*80)
    print("MODEL PERFORMANCE BY CLUSTER")
    print("="*80)
    
    results = []
    
    for cluster_name, mask in clusters.items():
        mask = mask.values if hasattr(mask, 'values') else mask
        n_samples = mask.sum()
        base_rate = y.iloc[mask].mean() if hasattr(y, 'iloc') else y[mask].mean()
        
        row = {'Cluster': cluster_name, 'N': n_samples, 'BaseRate': f"{base_rate:.2%}"}
        
        for model_name, preds in predictions.items():
            try:
                auc = roc_auc_score(y.iloc[mask] if hasattr(y, 'iloc') else y[mask], preds[mask])
                row[model_name] = auc
            except:
                row[model_name] = np.nan
        
        results.append(row)
    
    df_results = pd.DataFrame(results)
    
    # Print results
    model_cols = [c for c in df_results.columns if c not in ['Cluster', 'N', 'BaseRate']]
    
    print(f"\n{'Cluster':<30} {'N':>6} {'Base':>6} ", end='')
    for m in model_cols:
        print(f"{m[:10]:>11}", end='')
    print()
    print("-" * (45 + 11 * len(model_cols)))
    
    for _, row in df_results.iterrows():
        print(f"{row['Cluster']:<30} {row['N']:>6} {row['BaseRate']:>6} ", end='')
        aucs = {}
        for m in model_cols:
            val = row[m]
            if pd.notna(val):
                aucs[m] = val
                print(f"{val:>11.4f}", end='')
            else:
                print(f"{'N/A':>11}", end='')
        print()
    
    # Best model per cluster
    print("\n" + "="*80)
    print("BEST MODEL PER CLUSTER")
    print("="*80)
    
    for _, row in df_results.iterrows():
        aucs = {m: row[m] for m in model_cols if pd.notna(row[m])}
        if aucs:
            best_model = max(aucs, key=aucs.get)
            best_auc = aucs[best_model]
            print(f"{row['Cluster']:<30} -> {best_model:<12} (AUC: {best_auc:.4f})")
    
    # Save
    results_path = os.path.join(base_dir, "visualizations", "model_cluster_comparison_full.csv")
    df_results.to_csv(results_path, index=False)
    print(f"\nResults saved to: {results_path}")
    
    return df_results


if __name__ == "__main__":
    analyze_model_clusters_with_gru()
