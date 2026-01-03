"""
Generate Meta-Learner Submission Notebook
Uses GBDT + GRU + Cluster-Based Meta-Learner for inference
"""
import nbformat as nbf


def create_meta_learner_notebook():
    nb = nbf.v4.new_notebook()
    
    # Cell 1: Header
    nb.cells.append(nbf.v4.new_markdown_cell("""# Structural Break Detection - Meta-Learner Ensemble

**Architecture:** GBDT + GRU + Cluster-Based CatBoost Meta-Learner  
**Base Models:** 10-fold LightGBM + XGBoost, 5-fold Siamese GRU  
**Meta-Features:** 37 (predictions + cluster memberships + interactions)  
**OOF AUC:** 0.8129 (+6.6% over GBDT alone)
"""))

    # Cell 2: Setup and Imports (with CrunchDAO version specifiers as comments)
    setup_code = '''import os
import sys
import typing
import joblib  # @latest
import numpy as np  # @latest
import pandas as pd  # >= 2.0
import importlib.util
import scipy  # @latest
import scipy.stats
from scipy.signal import periodogram
from sklearn.decomposition import PCA  # scikit-learn @latest
from sklearn.preprocessing import StandardScaler
import torch  # @latest
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pywt  # PyWavelets @latest
import lightgbm  # @latest
import xgboost  # @latest
import catboost  # @latest
from catboost import CatBoostClassifier

print(f"PyTorch: {torch.__version__}")
print(f"Pandas: {pd.__version__}")
print(f"Scipy: {scipy.__version__}")
'''
    nb.cells.append(nbf.v4.new_code_cell(setup_code))

    # Cell 3: Model Definitions
    model_code = '''# GRU Model Definition
class Attention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)
    def forward(self, encoder_outputs):
        attn_weights = torch.softmax(self.attn(encoder_outputs), dim=1)
        return torch.sum(attn_weights * encoder_outputs, dim=1)

    class SiameseGRU(nn.Module):
        def __init__(self, input_dim=1, hidden_dim=64, num_layers=2, dropout=0.3):
            super().__init__()
            self.encoder = nn.GRU(input_dim, hidden_dim, batch_first=True, 
                                  bidirectional=True, num_layers=num_layers, dropout=dropout)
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

print("Model classes defined")
'''
    nb.cells.append(nbf.v4.new_code_cell(model_code))

    # Cell 4: Crunch Data Loading
    crunch_code = '''import crunch
crunch_tools = crunch.load_notebook()

print("Loading data...")
X_train, y_train, X_test = crunch_tools.load_data()

X_train = typing.cast(pd.DataFrame, X_train)
y_train = typing.cast(pd.Series, y_train)
X_test = typing.cast(pd.DataFrame, X_test)
print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
'''
    nb.cells.append(nbf.v4.new_code_cell(crunch_code))

    # Cell 5: Train function
    train_code = '''def train(X_train: pd.DataFrame, y_train: pd.DataFrame, model_directory_path: str):
    """Models are pre-trained locally."""
    print("Models are pre-trained locally - nothing to train.")
    return None
'''
    nb.cells.append(nbf.v4.new_code_cell(train_code))

    # Cell 6: Infer function (Meta-Learner)
    infer_code = '''def infer(X_test: pd.DataFrame, model_directory_path: str) -> pd.DataFrame:
    """Meta-Learner Ensemble Inference"""
    
    # Load features.py
    features_path = os.path.join(model_directory_path, 'features.py')
    if not os.path.exists(features_path):
        features_path = 'features.py'
    spec = importlib.util.spec_from_file_location("features", features_path)
    features_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(features_mod)
    extract_features = features_mod.extract_features_with_contagion
    
    # Extract features
    print("Extracting features...")
    features = extract_features(X_test)
    X_feat = features.fillna(0).replace([np.inf, -np.inf], 0)
    print(f"  Generated {X_feat.shape[1]} features")
    
    # Helper for model paths (CrunchDAO uses resources/ directory)
    def get_path(fname):
        for p in [os.path.join(model_directory_path, fname), 
                  os.path.join(model_directory_path, 'model', fname), 
                  os.path.join('resources', fname),
                  fname]:
            if os.path.exists(p): return p
        print(f"  WARNING: File not found: {fname}")
        return None
    
    # =====================
    # 1. GBDT Predictions
    # =====================
    print("\\nGBDT predictions...")
    gbdt_preds = []
    
    lgb_path = get_path('lgb_models.joblib')
    if lgb_path:
        lgb_models = joblib.load(lgb_path)
        for m in lgb_models:
            gbdt_preds.append(m.predict_proba(X_feat)[:, 1])
        print(f"  LightGBM: {len(lgb_models)} models")
    
    xgb_path = get_path('xgb_models.joblib')
    if xgb_path:
        xgb_models = joblib.load(xgb_path)
        for m in xgb_models:
            gbdt_preds.append(m.predict_proba(X_feat)[:, 1])
        print(f"  XGBoost: {len(xgb_models)} models")
    
    gbdt_avg = np.mean(gbdt_preds, axis=0) if gbdt_preds else np.full(len(X_feat), 0.5)
    lgb_avg = np.mean([gbdt_preds[i] for i in range(len(lgb_models))], axis=0) if lgb_path else gbdt_avg
    xgb_avg = np.mean([gbdt_preds[i] for i in range(len(lgb_models), len(gbdt_preds))], axis=0) if xgb_path else gbdt_avg
    
    # =====================
    # 2. GRU Predictions
    # =====================
    print("\\nGRU predictions...")
    device = torch.device("cpu")
    ds = TimeSeriesPairDataset(X_test, max_len=100)
    loader = DataLoader(ds, batch_size=256, shuffle=False)
    
    gru_preds_all = []
    for fold in range(10):  # 10 folds
        dl_path = get_path(f'dl_fold_{fold}.pth')
        if dl_path:
            # Use best hyperparameters from Optuna (Hidden=128, Layers=1)
            model = SiameseGRU(hidden_dim=128, num_layers=1, dropout=0.35)
            model.load_state_dict(torch.load(dl_path, map_location=device, weights_only=True))
            model.eval()
            fold_preds = []
            with torch.no_grad():
                for x0, x1 in loader:
                    out = model(x0, x1)
                    if out.dim() == 0: out = out.unsqueeze(0)
                    fold_preds.append(out.numpy())
            gru_preds_all.append(np.concatenate(fold_preds))
            print(f"  GRU Fold {fold}: loaded")
    
    gru_avg = np.mean(gru_preds_all, axis=0) if gru_preds_all else np.full(len(ds), 0.5)
    gru_series = pd.Series(gru_avg, index=ds.valid_ids)
    gru_pred = gru_series.reindex(features.index, fill_value=0.5).values
    
    # =====================
    # 3. Econometric Score
    # =====================
    econ_score = (
        X_feat['ks_stat'].clip(0, 1) * 0.3 + 
        X_feat['wasserstein'].clip(0, 1) * 0.25 + 
        X_feat['mannwhitney_score'].clip(0, 1) * 0.25 +
        X_feat['levene_score'].clip(0, 1) * 0.2
    ).values
    econ_pred = (econ_score - econ_score.min()) / (econ_score.max() - econ_score.min() + 1e-9)
    
    # =====================
    # 4. Cluster Memberships
    # =====================
    print("\\nComputing cluster memberships...")
    cluster_params = joblib.load(get_path('cluster_params.joblib'))
    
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
    
    # Tail risk clusters - use saved params, not test data stats!
    if 'kurtosis_diff' in X_feat.columns:
        kurt = np.abs(X_feat['kurtosis_diff'].values)
        memberships['heavy_tails'] = sigmoid_mem(kurt, 'kurt')
        memberships['light_tails'] = 1 - memberships['heavy_tails']
    else:
        memberships['heavy_tails'] = np.full(len(X_feat), 0.5)
        memberships['light_tails'] = np.full(len(X_feat), 0.5)
    
    if 'mad_diff' in X_feat.columns:
        mad = np.abs(X_feat['mad_diff'].values)
        memberships['high_outliers'] = sigmoid_mem(mad, 'mad')
        memberships['low_outliers'] = 1 - memberships['high_outliers']
    else:
        memberships['high_outliers'] = np.full(len(X_feat), 0.5)
        memberships['low_outliers'] = np.full(len(X_feat), 0.5)
    
    if 'skewness_diff' in X_feat.columns:
        skew = np.abs(X_feat['skewness_diff'].values)
        memberships['asymmetric'] = sigmoid_mem(skew, 'skew')
        memberships['symmetric'] = 1 - memberships['asymmetric']
    else:
        memberships['asymmetric'] = np.full(len(X_feat), 0.5)
        memberships['symmetric'] = np.full(len(X_feat), 0.5)
    
    # =====================
    # 5. Build Meta-Features
    # =====================
    print("\\nBuilding meta-features...")
    
    # helper for dict access
    def get_mem(name): return memberships.get(name, np.zeros(len(X_feat)))
    
    meta_X = pd.DataFrame({
        # Base predictions
        'lgb_pred': lgb_avg,
        'xgb_pred': xgb_avg,
        'gbdt_pred': gbdt_avg,
        'gru_pred': gru_pred,
        'econ_pred': econ_pred,
        
        # Cluster memberships
        'low_vol': get_mem('low_vol'),
        'high_vol': get_mem('high_vol'),
        'low_dist': get_mem('low_dist'),
        'high_dist': get_mem('high_dist'),
        'weak_break': get_mem('weak_break'),
        'strong_break': get_mem('strong_break'),
        
        # Interactions: GBDT * cluster
        'gbdt_x_low_vol': gbdt_avg * get_mem('low_vol'),
        'gbdt_x_high_vol': gbdt_avg * get_mem('high_vol'),
        'gbdt_x_low_dist': gbdt_avg * get_mem('low_dist'),
        'gbdt_x_high_dist': gbdt_avg * get_mem('high_dist'),
        
        # Interactions: GRU * cluster (GRU excels on subtle breaks)
        'gru_x_low_vol': gru_pred * get_mem('low_vol'),
        'gru_x_high_vol': gru_pred * get_mem('high_vol'),
        'gru_x_low_dist': gru_pred * get_mem('low_dist'),
        'gru_x_high_dist': gru_pred * get_mem('high_dist'),
        'gru_x_weak_break': gru_pred * get_mem('weak_break'),
        'gru_x_strong_break': gru_pred * get_mem('strong_break'),
        
        # Difference/ratio features
        'gbdt_minus_gru': gbdt_avg - gru_pred,
        'gbdt_minus_econ': gbdt_avg - econ_pred,
        'gru_minus_econ': gru_pred - econ_pred,
        'lgb_minus_xgb': lgb_avg - xgb_avg,
    })
    
    # Add tail risk cluster features dynamically
    tail_risk_clusters = ['heavy_tails', 'light_tails', 'wide_tails', 'narrow_tails', 
                         'high_outliers', 'low_outliers', 'heavy_evt', 'light_evt',
                         'asymmetric', 'symmetric']
    
    for clust in tail_risk_clusters:
        if clust in memberships:
            vals = memberships[clust]
            meta_X[clust] = vals
            # Add interactions with model predictions
            meta_X[f'gbdt_x_{clust}'] = gbdt_avg * vals
            meta_X[f'gru_x_{clust}'] = gru_pred * vals
            
    print(f"  Meta features: {meta_X.shape[1]}")
    
    # =====================
    # 6. Meta-Learner Prediction
    # =====================
    print("\\nMeta-learner prediction...")
    meta_scaler = joblib.load(get_path('meta_scaler.joblib'))
    meta_model = joblib.load(get_path('meta_learner.joblib'))
    
    # Try to load metadata, default to logistic if missing
    try:
        meta_type = joblib.load(get_path('meta_model_type.joblib'))
    except:
        meta_type = 'logistic'
        
    print(f"  Meta-learner type: {meta_type}")
    
    # Prepare features for meta-learner
    if meta_type == 'catboost':
        # Add hard categorical features
        print("  Adding categorical features for CatBoost...")
        cat_params = cluster_params.get('cat_features', [])
        
        # We need to recreate the same categorical logic as training
        meta_X['cat_volatility'] = np.where(memberships['low_vol'] > 0.5, 'low_vol', 'high_vol')
        meta_X['cat_distance'] = np.where(memberships['low_dist'] > 0.5, 'low_dist', 'high_dist')
        meta_X['cat_break'] = np.where(memberships['weak_break'] > 0.5, 'weak_break', 'strong_break')
        meta_X['cat_vol_dist'] = meta_X['cat_volatility'] + '_' + meta_X['cat_distance']
        
        # CatBoost handles raw features (no scaling needed usually, or specific scaling)
        # But if we trained with specific columns, we must match
        # For simplicity in this script, pass meta_X directly as CatBoost handles it
        X_final = meta_X
        
    else:
        # Logistic/LightGBM: Use numeric features only and scale
        # Identify numeric columns (exclude any strings we might have added or ensure none exist)
        numeric_cols = [c for c in meta_X.columns if meta_X[c].dtype != 'object']
        X_numeric = meta_X[numeric_cols]
        X_final = meta_scaler.transform(X_numeric)
    
    # Predict (handle single model or list of models)
    if isinstance(meta_model, list):
        print(f"  Ensemble of {len(meta_model)} models")
        preds = []
        for m in meta_model:
            preds.append(m.predict_proba(X_final)[:, 1])
        final_preds = np.mean(preds, axis=0)
    else:
        print("  Single model")
        final_preds = meta_model.predict_proba(X_final)[:, 1]
    
    print(f"  Predictions complete!")
    
    return pd.Series(final_preds, index=features.index, name='structural_breakpoint')
'''
    nb.cells.append(nbf.v4.new_code_cell(infer_code))

    # Cell 7: Submit
    submit_code = '''crunch_tools.submit(
    train=train,
    infer=infer
)
'''
    nb.cells.append(nbf.v4.new_code_cell(submit_code))

    return nb


if __name__ == "__main__":
    nb = create_meta_learner_notebook()
    
    with open('submission_meta/submission_notebook.ipynb', 'w') as f:
        nbf.write(nb, f)
    
    print("Created submission_meta/submission_notebook.ipynb")
