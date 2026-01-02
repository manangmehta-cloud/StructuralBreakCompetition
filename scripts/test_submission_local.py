"""
Local Submission Test - Simulates Cloud Execution

This script:
1. Loads the submission notebook as Python code
2. Runs extract_features on test data
3. Runs the infer function with model directory
4. Verifies output format matches CrunchDAO requirements
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import scipy.stats
from scipy.signal import periodogram
from scipy.optimize import minimize_scalar
import joblib
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# Set paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
SUBMISSION_DIR = os.path.join(PROJECT_DIR, 'submission')
DATA_DIR = os.path.join(PROJECT_DIR, 'data')

print("=" * 60)
print("LOCAL SUBMISSION TEST - Simulating Cloud Execution")
print("=" * 60)
print(f"Submission dir: {SUBMISSION_DIR}")
print()

# ============================================================
# Load the notebook code directly (simulating cloud execution)
# ============================================================

# Helper functions (from notebook)
def get_mad(x):
    if len(x) < 2: return 0.0
    return np.median(np.abs(x - np.median(x)))

def huber_location(x, delta=1.345):
    if len(x) < 2:
        return np.mean(x) if len(x) > 0 else 0.0
    try:
        def huber_loss(mu):
            residuals = x - mu
            return np.sum(np.where(np.abs(residuals) <= delta, 0.5 * residuals**2, delta * (np.abs(residuals) - 0.5 * delta)))
        result = minimize_scalar(huber_loss, bounds=(np.min(x), np.max(x)), method='bounded')
        return result.x
    except:
        return np.median(x)

def get_spectral_entropy(x, fs=1.0):
    if len(x) < 2: return 0
    f, Pxx = periodogram(x, fs)
    psd_norm = Pxx / (np.sum(Pxx) + 1e-12)
    return -np.sum(psd_norm * np.log2(psd_norm + 1e-12))

def get_cusum_range(x):
    if len(x) < 2: return 0
    centered = x - np.mean(x)
    cs = np.cumsum(centered)
    return np.max(cs) - np.min(cs)

def get_autocorr(x, lag=1):
    if len(x) <= lag + 1: return 0.0
    try:
        return np.corrcoef(x[:-lag], x[lag:])[0, 1]
    except:
        return 0.0

def get_zero_crossing_rate(x):
    if len(x) < 2: return 0.0
    centered = x - np.mean(x)
    signs = np.sign(centered)
    return np.sum(np.abs(np.diff(signs)) > 0) / len(x)

def get_rolling_stats(x, window):
    if len(x) < window:
        return np.mean(x), np.std(x), np.max(x) - np.min(x)
    try:
        shape = (x.shape[0] - window + 1, window)
        strides = (x.strides[0], x.strides[0])
        rolling = np.lib.stride_tricks.as_strided(x, shape=shape, strides=strides)
        return np.mean(rolling, axis=1).mean(), np.std(rolling, axis=1).mean(), np.ptp(rolling, axis=1).mean()
    except:
        return np.mean(x), np.std(x), np.max(x) - np.min(x)

def get_hurst(ts):
    if len(ts) < 10: return 0.5
    try:
        lags = range(2, min(20, len(ts)//2))
        tau = [np.std(np.subtract(ts[lag:], ts[:-lag])) for lag in lags]
        if len(tau) < 2: return 0.5
        return np.polyfit(np.log(list(lags)), np.log(tau), 1)[0] * 2.0
    except:
        return 0.5

def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    '''Extract statistical features comparing pre/post segments.'''
    if 'id' in df.columns:
        id_col = 'id'
        group_keys = ['id', 'period']
    else:
        id_col = df.index.name or 'id'
        group_keys = [pd.Grouper(level='id'), 'period']
    
    id_grouper = df.groupby(id_col)
    grouped = df.groupby(group_keys)['value']
    
    # Basic Moments per period (backward-compatible kurtosis)
    def safe_kurtosis(x):
        if len(x) < 4:
            return 0
        try:
            return x.kurt()
        except AttributeError:
            return scipy.stats.kurtosis(x.values, fisher=True, nan_policy='omit')
    
    stats = grouped.agg([
        'mean', 'var', 'skew',
        ('kurtosis', safe_kurtosis)
    ])
    
    # Unstack to get mean_0, mean_1, var_0, var_1, etc.
    stats_unstacked = stats.unstack(level='period')
    stats_unstacked.columns = [f"{col}_{period}" for col, period in stats_unstacked.columns]
    
    features = pd.DataFrame(index=stats_unstacked.index)
    
    # Calculate moment differences
    for metric in ['mean', 'var', 'skew', 'kurtosis']:
        p0, p1 = f"{metric}_0", f"{metric}_1"
        if p0 in stats_unstacked.columns and p1 in stats_unstacked.columns:
            features[f"{metric}_diff"] = stats_unstacked[p1] - stats_unstacked[p0]
            features[f"{metric}_abs_diff"] = np.abs(features[f"{metric}_diff"])
            features[f"{metric}_ratio"] = stats_unstacked[p1] / (stats_unstacked[p0] + 1e-9)
    
    def calc_advanced(group):
        v0 = group.loc[group['period'] == 0, 'value'].values
        v1 = group.loc[group['period'] == 1, 'value'].values
        
        res = {}
        
        if len(v0) < 2 or len(v1) < 2:
            return pd.Series(res)
        
        # Distances
        res['wasserstein'] = scipy.stats.wasserstein_distance(v0, v1)
        res['ks_stat'] = scipy.stats.ks_2samp(v0, v1).statistic
        try:
            res['energy_dist'] = scipy.stats.energy_distance(v0, v1)
        except:
            res['energy_dist'] = np.nan
        
        # Robust Statistics
        res['mad_0'] = get_mad(v0)
        res['mad_1'] = get_mad(v1)
        res['mad_diff'] = res['mad_1'] - res['mad_0']
        res['mad_ratio'] = res['mad_1'] / (res['mad_0'] + 1e-8)
        
        res['huber_0'] = huber_location(v0)
        res['huber_1'] = huber_location(v1)
        res['huber_diff'] = res['huber_1'] - res['huber_0']
        res['huber_ratio'] = res['huber_1'] / (res['huber_0'] + 1e-8) if abs(res['huber_0']) > 1e-8 else 1.0
        
        # Econometric Tests
        try:
            _, mw_pval = scipy.stats.mannwhitneyu(v0, v1, alternative='two-sided')
            res['mannwhitney_score'] = 1 - mw_pval
        except:
            res['mannwhitney_score'] = 0.5
        
        try:
            _, lev_pval = scipy.stats.levene(v0, v1)
            res['levene_score'] = 1 - lev_pval
        except:
            res['levene_score'] = 0.5
        
        try:
            _, ab_pval = scipy.stats.ansari(v0, v1)
            res['ansari_score'] = 1 - ab_pval
        except:
            res['ansari_score'] = 0.5
        
        try:
            _, mood_pval, _, _ = scipy.stats.median_test(v0, v1)
            res['mood_score'] = 1 - mood_pval
        except:
            res['mood_score'] = 0.5

        # Power Features
        res['se_0'] = get_spectral_entropy(v0)
        res['se_1'] = get_spectral_entropy(v1)
        res['se_diff'] = res['se_1'] - res['se_0']
        
        res['hurst_0'] = get_hurst(v0)
        res['hurst_1'] = get_hurst(v1)
        res['hurst_diff'] = res['hurst_1'] - res['hurst_0']
        
        res['cusum_0'] = get_cusum_range(v0)
        res['cusum_1'] = get_cusum_range(v1)
        res['cusum_diff'] = res['cusum_1'] - res['cusum_0']
        
        # Quantile Features
        for q in [0.05, 0.25, 0.5, 0.75, 0.95]:
            q_name = f"q{int(q*100)}"
            res[f'{q_name}_0'] = np.quantile(v0, q)
            res[f'{q_name}_1'] = np.quantile(v1, q)
            res[f'{q_name}_diff'] = res[f'{q_name}_1'] - res[f'{q_name}_0']
        
        iqr_0 = np.quantile(v0, 0.75) - np.quantile(v0, 0.25)
        iqr_1 = np.quantile(v1, 0.75) - np.quantile(v1, 0.25)
        res['iqr_0'] = iqr_0
        res['iqr_1'] = iqr_1
        res['iqr_diff'] = iqr_1 - iqr_0
        res['iqr_ratio'] = iqr_1 / (iqr_0 + 1e-8)
        
        # First/Second Order Differences
        diff1_0 = np.diff(v0)
        diff1_1 = np.diff(v1)
        
        res['diff1_mean_0'] = np.mean(diff1_0) if len(diff1_0) > 0 else 0
        res['diff1_mean_1'] = np.mean(diff1_1) if len(diff1_1) > 0 else 0
        res['diff1_mean_diff'] = res['diff1_mean_1'] - res['diff1_mean_0']
        
        res['diff1_std_0'] = np.std(diff1_0) if len(diff1_0) > 0 else 0
        res['diff1_std_1'] = np.std(diff1_1) if len(diff1_1) > 0 else 0
        res['diff1_std_diff'] = res['diff1_std_1'] - res['diff1_std_0']
        
        diff2_0 = np.diff(v0, n=2) if len(v0) > 2 else np.array([0])
        diff2_1 = np.diff(v1, n=2) if len(v1) > 2 else np.array([0])
        
        res['diff2_mean_diff'] = np.mean(diff2_1) - np.mean(diff2_0)
        res['diff2_std_diff'] = np.std(diff2_1) - np.std(diff2_0)
        
        if len(diff1_0) > 1 and len(diff1_1) > 1:
            sign_changes_0 = np.sum(np.abs(np.diff(np.sign(diff1_0))) > 0)
            sign_changes_1 = np.sum(np.abs(np.diff(np.sign(diff1_1))) > 0)
            res['trend_reversals_diff'] = sign_changes_1 - sign_changes_0
        else:
            res['trend_reversals_diff'] = 0
        
        # Multi-Scale Rolling Statistics
        for window in [10, 25, 50]:
            rm_0, rs_0, rr_0 = get_rolling_stats(v0, window)
            rm_1, rs_1, rr_1 = get_rolling_stats(v1, window)
            res[f'roll_mean_diff_w{window}'] = rm_1 - rm_0
            res[f'roll_std_diff_w{window}'] = rs_1 - rs_0
            res[f'roll_range_diff_w{window}'] = rr_1 - rr_0
        
        # Extremal Features
        res['max_0'] = np.max(v0)
        res['max_1'] = np.max(v1)
        res['max_diff'] = res['max_1'] - res['max_0']
        
        res['min_0'] = np.min(v0)
        res['min_1'] = np.min(v1)
        res['min_diff'] = res['min_1'] - res['min_0']
        
        res['range_0'] = res['max_0'] - res['min_0']
        res['range_1'] = res['max_1'] - res['min_1']
        res['range_diff'] = res['range_1'] - res['range_0']
        
        global_mean = np.mean(np.concatenate([v0, v1]))
        global_std = np.std(np.concatenate([v0, v1]))
        threshold = 2 * global_std
        extreme_count_0 = np.sum(np.abs(v0 - global_mean) > threshold) / len(v0)
        extreme_count_1 = np.sum(np.abs(v1 - global_mean) > threshold) / len(v1)
        res['extreme_rate_diff'] = extreme_count_1 - extreme_count_0
        
        # ACF Features
        for lag in [1, 2, 5, 10]:
            acf_0 = get_autocorr(v0, lag)
            acf_1 = get_autocorr(v1, lag)
            res[f'acf_lag{lag}_diff'] = acf_1 - acf_0
        
        if len(diff1_0) > 10 and len(diff1_1) > 10:
            sq_ret_0 = diff1_0 ** 2
            sq_ret_1 = diff1_1 ** 2
            vol_acf_0 = get_autocorr(sq_ret_0, lag=1)
            vol_acf_1 = get_autocorr(sq_ret_1, lag=1)
            res['vol_clustering_diff'] = vol_acf_1 - vol_acf_0
        else:
            res['vol_clustering_diff'] = 0
        
        # Zero-Crossing Rate
        res['zcr_0'] = get_zero_crossing_rate(v0)
        res['zcr_1'] = get_zero_crossing_rate(v1)
        res['zcr_diff'] = res['zcr_1'] - res['zcr_0']

        return pd.Series(res)

    advanced_feats = id_grouper.apply(calc_advanced)
    features = features.join(advanced_feats)
    
    return features

# ============================================================
# DL Model Definitions
# ============================================================

def standardize_joint(s1, s2):
    if len(s1) == 0 or len(s2) == 0:
        return s1, s2
    combined = np.concatenate([s1, s2])
    mean, std = np.mean(combined), np.std(combined) + 1e-6
    return (s1 - mean) / std, (s2 - mean) / std

class TimeSeriesPairDataset(Dataset):
    def __init__(self, X_df, y_df=None, max_len=100):
        self.max_len = max_len
        
        if 'id' in X_df.columns:
            grouper = X_df.groupby('id')
            self.ids = X_df['id'].unique()
        else:
            grouper = X_df.groupby(level='id')
            self.ids = X_df.index.get_level_values('id').unique()
            
        if y_df is not None:
            self.y = y_df.loc[self.ids].values if isinstance(y_df, pd.Series) else y_df.loc[self.ids, 'structural_breakpoint'].values
        else:
            self.y = None

        self.X_pairs = []
        valid_indices = []
        
        for i, uid in enumerate(self.ids):
            try:
                group = grouper.get_group(uid)
                v0 = group.loc[group['period'] == 0, 'value'].values
                v1 = group.loc[group['period'] == 1, 'value'].values
                
                v0, v1 = standardize_joint(v0, v1)

                s0 = self._pad_truncate(v0, is_pre=True)
                s1 = self._pad_truncate(v1, is_pre=False)
                
                self.X_pairs.append(np.stack([s0, s1]))
                valid_indices.append(i)
                
            except KeyError:
                pass
                
        self.X_pairs = np.array(self.X_pairs, dtype=np.float32)
        self.X_pairs = torch.tensor(self.X_pairs)
        
        if self.y is not None:
            self.y = self.y[valid_indices]
            self.y = torch.tensor(self.y, dtype=torch.float32)
        self.ids = self.ids[valid_indices]

    def _pad_truncate(self, seq, is_pre=True):
        if len(seq) > self.max_len:
            return seq[-self.max_len:] if is_pre else seq[:self.max_len]
        else:
            pad_len = self.max_len - len(seq)
            return np.pad(seq, (pad_len, 0), mode='constant')

    def __len__(self):
        return len(self.X_pairs)

    def __getitem__(self, idx):
        if self.y is not None:
            return self.X_pairs[idx][0], self.X_pairs[idx][1], self.y[idx]
        return self.X_pairs[idx][0], self.X_pairs[idx][1]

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

# ============================================================
# MAIN TEST
# ============================================================
if __name__ == "__main__":
    # Load test data
    print("Step 1: Loading data...")
    # Use reduced test file which loads correctly
    test_file = os.path.join(DATA_DIR, 'X_test.reduced.parquet')
    try:
        X_train = pd.read_parquet(test_file, engine='fastparquet')
        print(f"  Loaded from X_test.reduced.parquet")
    except Exception as e:
        print(f"  fastparquet failed: {e}")
        try:
            X_train = pd.read_parquet(test_file)
        except Exception as e2:
            print(f"  FATAL: Cannot load data: {e2}")
            sys.exit(1)
    
    # Take a small sample for testing
    # Handle both cases: id as column or as index
    if 'id' in X_train.columns:
        sample_ids = X_train['id'].unique()[:100]
        X_test = X_train[X_train['id'].isin(sample_ids)].copy()
    else:
        # id is in the index
        sample_ids = X_train.index.get_level_values('id').unique()[:100]
        X_test = X_train.loc[sample_ids].copy()
        # Reset index to make id a column for easier processing
        X_test = X_test.reset_index()
    
    print(f"  Using {len(sample_ids)} series for testing")
    print(f"  Test data shape: {X_test.shape}")
    print()
    
    # Step 2: Extract features
    print("Step 2: Extracting features...")
    features = extract_features(X_test)
    print(f"  Generated {len(features.columns)} features")
    print(f"  Feature shape: {features.shape}")
    print()
    
    # Step 3: Load preprocessors and check feature alignment
    print("Step 3: Loading preprocessors...")
    scaler = joblib.load(os.path.join(SUBMISSION_DIR, 'scaler.joblib'))
    pca = joblib.load(os.path.join(SUBMISSION_DIR, 'pca.joblib'))
    selected_features = joblib.load(os.path.join(SUBMISSION_DIR, 'selected_features.joblib'))
    
    print(f"  Scaler expects {scaler.n_features_in_} features")
    print(f"  Selected features: {len(selected_features)}")
    print()
    
    # Check feature alignment
    print("Step 4: Checking feature alignment...")
    X_feat = features.fillna(0)
    valid_cols = [c for c in selected_features if c in X_feat.columns]
    missing_cols = [c for c in selected_features if c not in X_feat.columns]
    
    if missing_cols:
        print(f"  ❌ MISSING {len(missing_cols)} features:")
        for c in missing_cols[:10]:
            print(f"     - {c}")
        if len(missing_cols) > 10:
            print(f"     ... and {len(missing_cols) - 10} more")
    else:
        print(f"  ✅ All {len(selected_features)} selected features present!")
    print()
    
    # Step 5: Transform features
    print("Step 5: Transforming features...")
    X_feat = X_feat[valid_cols]
    X_scaled = scaler.transform(X_feat)
    X_pca = pca.transform(X_scaled)
    X_final = np.hstack([X_scaled, X_pca])
    print(f"  Final feature matrix: {X_final.shape}")
    print()
    
    # Step 6: Load XGBoost models and predict
    print("Step 6: XGBoost inference...")
    xgb_preds_folds = []
    for fold in range(5):
        model_path = os.path.join(SUBMISSION_DIR, f'xgb_fold_{fold}.joblib')
        if os.path.exists(model_path):
            model = joblib.load(model_path)
            preds = model.predict_proba(X_final)[:, 1]
            xgb_preds_folds.append(preds)
            print(f"  Fold {fold}: loaded, mean pred = {np.mean(preds):.4f}")
    
    if xgb_preds_folds:
        avg_xgb = np.mean(xgb_preds_folds, axis=0)
        print(f"  ✅ XGBoost ensemble mean: {np.mean(avg_xgb):.4f}")
    print()
    
    # Step 7: Load DL models and predict
    print("Step 7: Siamese GRU inference...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")
    
    try:
        ds = TimeSeriesPairDataset(X_test, y_df=None, max_len=100)
        loader = DataLoader(ds, batch_size=256, shuffle=False)
        
        dl_fold_preds = []
        for fold in range(5):
            dl_path = os.path.join(SUBMISSION_DIR, f'dl_fold_{fold}.pth')
            if os.path.exists(dl_path):
                model = SiameseGRU(input_dim=1, hidden_dim=64, dropout=0.3)
                model.load_state_dict(torch.load(dl_path, map_location=device))
                model.to(device)
                model.eval()
                
                fold_preds = []
                with torch.no_grad():
                    for x0, x1 in loader:
                        x0, x1 = x0.to(device), x1.to(device)
                        out = model(x0, x1)
                        fold_preds.append(out.cpu().numpy())
                
                if fold_preds:
                    fold_preds = np.concatenate(fold_preds)
                    dl_fold_preds.append(fold_preds)
                    print(f"  Fold {fold}: loaded, mean pred = {np.mean(fold_preds):.4f}")
        
        if dl_fold_preds:
            avg_dl = np.mean(dl_fold_preds, axis=0)
            print(f"  ✅ DL ensemble mean: {np.mean(avg_dl):.4f}")
    except Exception as e:
        print(f"  ⚠️ DL error: {e}")
        avg_dl = np.full(len(sample_ids), 0.5)
    print()
    
    # Step 8: Final ensemble
    print("Step 8: Final ensemble prediction...")
    # Apply learned weights
    preds_xgb = pd.Series(avg_xgb, index=features.index)
    preds_dl = pd.Series(avg_dl, index=ds.ids if 'ds' in dir() else features.index)
    preds_dl = preds_dl.reindex(features.index, fill_value=0.5)
    
    # Normalize mad_diff and huber_diff
    mad_diff = features['mad_diff'].fillna(0.0).abs()
    mad_norm = (mad_diff - mad_diff.min()) / (mad_diff.max() - mad_diff.min() + 1e-8)
    
    huber_diff = features['huber_diff'].fillna(0.0).abs()
    huber_norm = (huber_diff - huber_diff.min()) / (huber_diff.max() - huber_diff.min() + 1e-8)
    
    final_preds = (
        0.3729 * preds_xgb +
        0.3290 * preds_dl +
        0.1884 * features['ks_stat'].fillna(0.5) +
        0.0477 * features['wasserstein'].fillna(0.5) +
        0.0203 * mad_norm +
        0.0150 * features['mannwhitney_score'].fillna(0.5) +
        0.0113 * features['mood_score'].fillna(0.5) +
        0.0089 * features['levene_score'].fillna(0.5) +
        0.0047 * huber_norm +
        0.0019 * features['ansari_score'].fillna(0.5)
    )
    
    print(f"  Final predictions: {len(final_preds)} samples")
    print(f"  Mean: {final_preds.mean():.4f}, Std: {final_preds.std():.4f}")
    print(f"  Min: {final_preds.min():.4f}, Max: {final_preds.max():.4f}")
    print()
    
    # Step 9: Validate output format
    print("Step 9: Validating output format...")
    checks = {
        'Predictions are Series': isinstance(final_preds, pd.Series),
        'No NaN values': not final_preds.isna().any(),
        'Values in [0, 1]': (final_preds >= 0).all() and (final_preds <= 1).all(),
        'Correct length': len(final_preds) == len(sample_ids),
    }
    
    all_pass = True
    for check, result in checks.items():
        status = '✅' if result else '❌'
        if not result:
            all_pass = False
        print(f"  {check}: {status}")
    
    print()
    print("=" * 60)
    if all_pass:
        print("✅ LOCAL TEST PASSED - Ready for cloud submission!")
    else:
        print("❌ LOCAL TEST FAILED - Please review errors above")
    print("=" * 60)
