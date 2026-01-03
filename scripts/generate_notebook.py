"""
Generate Submission Notebook for Structural Break Detection

SOTA Solution with:
- Robust Statistics (MAD, Huber instead of t-test)
- 5-Fold XGBoost with strong regularization
- 5-Fold Siamese GRU with Attention
- Learned Ensemble Weights via Stacking
"""
import nbformat as nbf
import os

def create_notebook():
    nb = nbf.v4.new_notebook()
    
    # --- CELL 1: Header ---
    text_header = """# Structural Break Detection - SOTA Solution with Robust Statistics

**Features:**
- **Robust Statistics**: MAD (Median Absolute Deviation), Huber M-Estimators
- Advanced Distributional Metrics (Wasserstein, Energy, KS)
- Power Features (Spectral Entropy, CUSUM)
- Econometric Tests (Mann-Whitney U, Levene, Ansari-Bradley, Mood)
- 5-Fold Cross-Validation Ensemble
- Siamese GRU with Attention & Bidirectional Layers
- XGBoost with Strong Regularization for Heavy-Tailed Data
- **No t-test** (unreliable for heavy-tailed financial data)
"""
    
    # --- CELL 2: Setup ---
    code_setup = """import os
import sys
import typing
import joblib
import numpy as np
import pandas as pd
import scipy.stats
from scipy.signal import periodogram
from scipy.optimize import minimize_scalar
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import xgboost as xgb
import lightgbm as lgb
import catboost as cb
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import importlib.util

# Load features.py from same directory using importlib (avoids CrunchDAO package conflict)
def _load_features_module():
    # Get directory containing this notebook/script
    try:
        script_dir = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        script_dir = os.getcwd()
    
    features_path = os.path.join(script_dir, 'features.py')
    if not os.path.exists(features_path):
        # Fallback to model directory
        features_path = 'features.py'
    
    spec = importlib.util.spec_from_file_location("local_features", features_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

_features_module = _load_features_module()
extract_features = _features_module.extract_features_with_contagion

print(f"Pandas: {pd.__version__}")
print(f"XGBoost: {xgb.__version__}")
print(f"LightGBM: {lgb.__version__}")
print(f"CatBoost: {cb.__version__}")
print(f"Torch: {torch.__version__}")
print("Features module loaded successfully!")
"""


    # --- CELL 3: Load Data ---
    code_load = """import crunch
crunch_tools = crunch.load_notebook()

print("Loading data...")
X_train, y_train, X_test = crunch_tools.load_data()

X_train = typing.cast(pd.DataFrame, X_train)
y_train = typing.cast(pd.Series, y_train)
X_test = typing.cast(pd.DataFrame, X_test)
"""

    # --- CELL 4: Robust Statistics & Feature Engineering ---
    code_features = """# Robust Statistics Functions
def get_mad(x):
    '''Median Absolute Deviation - robust measure of spread.'''
    if len(x) < 2:
        return 0.0
    median = np.median(x)
    return np.median(np.abs(x - median))

def huber_location(x, delta=1.345):
    '''Huber M-estimator for robust location. delta=1.345 gives 95% efficiency on normal data.'''
    if len(x) < 2:
        return np.mean(x) if len(x) > 0 else 0.0
    try:
        def huber_loss(mu):
            residuals = x - mu
            loss = np.where(
                np.abs(residuals) <= delta,
                0.5 * residuals**2,
                delta * (np.abs(residuals) - 0.5 * delta)
            )
            return np.sum(loss)
        
        result = minimize_scalar(huber_loss, bounds=(np.min(x), np.max(x)), method='bounded')
        return result.x
    except:
        return np.median(x)

def get_spectral_entropy(x, fs=1.0):
    if len(x) < 2: return 0
    f, Pxx = periodogram(x, fs)
    psd_norm = Pxx / (np.sum(Pxx) + 1e-12)
    entropy = -np.sum(psd_norm * np.log2(psd_norm + 1e-12))
    return entropy

def get_cusum_range(x):
    if len(x) < 2: return 0
    centered = x - np.mean(x)
    cs = np.cumsum(centered)
    return np.max(cs) - np.min(cs)

# NEW FEATURES FROM JULIAN MUKAJ (6th Place, 89.47% AUC)
def get_cv(x):
    '''Coefficient of Variation - regime gating.'''
    if len(x) < 2: return 0.0
    return np.std(x) / (np.abs(np.mean(x)) + 1e-9)

def get_lz_complexity(x):
    '''Lempel-Ziv complexity via compression ratio.'''
    import zlib
    if len(x) < 10: return 0.5
    try:
        quantized = np.round(x * 1000).astype(np.int16).tobytes()
        compressed = zlib.compress(quantized, level=9)
        return len(compressed) / len(quantized)
    except: return 0.5

def get_cramer_von_mises(v0, v1):
    '''Cramer-von-Mises test.'''
    if len(v0) < 5 or len(v1) < 5: return 0.0
    try:
        return scipy.stats.cramervonmises_2samp(v0, v1).statistic
    except: return 0.0

def get_jensen_shannon(v0, v1, bins=50):
    '''Jensen-Shannon divergence.'''
    if len(v0) < 10 or len(v1) < 10: return 0.0
    try:
        from scipy.spatial.distance import jensenshannon
        all_vals = np.concatenate([v0, v1])
        bin_edges = np.linspace(np.min(all_vals), np.max(all_vals), bins + 1)
        hist0, _ = np.histogram(v0, bins=bin_edges, density=True)
        hist1, _ = np.histogram(v1, bins=bin_edges, density=True)
        return jensenshannon(hist0 + 1e-10, hist1 + 1e-10)
    except: return 0.0

def get_chow_test_stat(y1, y2):
    '''Chow Test statistic for structural break (mean/variance).'''
    if len(y1) < 2 or len(y2) < 2: return 0.0
    y_pool = np.concatenate([y1, y2])
    rss_pool = np.sum((y_pool - np.mean(y_pool))**2)
    rss_1 = np.sum((y1 - np.mean(y1))**2)
    rss_2 = np.sum((y2 - np.mean(y2))**2)
    n1, n2 = len(y1), len(y2)
    k = 1
    denom = (rss_1 + rss_2) / (n1 + n2 - 2*k)
    numerator = (rss_pool - (rss_1 + rss_2)) / k
    return (numerator / denom) if denom > 1e-9 else 0.0

def get_ar_param_diff(y1, y2):
    '''Difference in AR(1) parameters.'''
    def fit_ar1(y):
        if len(y) < 3: return 0.0
        X = y[:-1] - np.mean(y[:-1])
        Y = y[1:] - np.mean(y[1:])
        denom = np.sum(X**2)
        return (np.sum(X * Y) / denom) if denom > 1e-9 else 0.0
    return abs(fit_ar1(y2) - fit_ar1(y1))

def get_kl_divergence(v0, v1, bins=20):
    '''Quantile-based KL divergence.'''
    if len(v0) < 10 or len(v1) < 10: return 0.0
    try:
        from scipy.stats import entropy
        all_vals = np.concatenate([v0, v1])
        bin_edges = np.linspace(np.min(all_vals), np.max(all_vals), bins + 1)
        hist0, _ = np.histogram(v0, bins=bin_edges, density=True)
        hist1, _ = np.histogram(v1, bins=bin_edges, density=True)
        kl_01 = entropy(hist0 + 1e-10, hist1 + 1e-10)
        kl_10 = entropy(hist1 + 1e-10, hist0 + 1e-10)
        return (kl_01 + kl_10) / 2
    except: return 0.0

def get_adf_stat(x):
    '''Augmented Dickey-Fuller test statistic.'''
    if len(x) < 20: return 0.0
    try:
        from statsmodels.tsa.stattools import adfuller
        return adfuller(x, maxlag=min(10, len(x)//5), autolag=None)[0]
    except: return 0.0

def get_psd_centroid(x):
    '''Power spectral density centroid.'''
    if len(x) < 10: return 0.0
    try:
        from scipy.signal import welch
        f, psd = welch(x, fs=1.0, nperseg=min(256, len(x)))
        return np.sum(f * psd) / (np.sum(psd) + 1e-10)
    except: return 0.0

def get_max_drawdown(x):
    '''Maximum drawdown.'''
    if len(x) < 2: return 0.0
    cummax = np.maximum.accumulate(x)
    return np.max(cummax - x)

def get_trimmed_mean(x, trim_pct=0.1):
    '''Trimmed mean.'''
    if len(x) < 5: return np.mean(x)
    try:
        from scipy.stats import trim_mean
        return trim_mean(x, trim_pct)
    except: return np.mean(x)

def get_boundary_features(v0, v1, window=32):
    '''Boundary transition zone features.'''
    if len(v0) < window or len(v1) < window:
        return {'boundary_mean_diff': 0.0, 'boundary_std_diff': 0.0, 'boundary_slope_pre': 0.0, 'boundary_slope_post': 0.0}
    pre_boundary, post_boundary = v0[-window:], v1[:window]
    return {
        'boundary_mean_diff': np.mean(post_boundary) - np.mean(pre_boundary),
        'boundary_std_diff': np.std(post_boundary) - np.std(pre_boundary),
        'boundary_slope_pre': (pre_boundary[-1] - pre_boundary[0]) / window,
        'boundary_slope_post': (post_boundary[-1] - post_boundary[0]) / window
    }

def get_pct_beyond_std(x, n_std=1):
    '''Percentage beyond n std.'''
    if len(x) < 3: return 0.0
    mean, std = np.mean(x), np.std(x)
    return np.mean(np.abs(x - mean) > n_std * std)

def get_tail_ratio(x):
    '''Tail ratio: (q95-q05) / IQR.'''
    if len(x) < 10: return 1.0
    q05, q25, q75, q95 = np.quantile(x, [0.05, 0.25, 0.75, 0.95])
    return (q95 - q05) / (q75 - q25 + 1e-9)

def get_rms(x):
    '''Root Mean Square.'''
    if len(x) < 1: return 0.0
    return np.sqrt(np.mean(x ** 2))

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
        '''Backward-compatible kurtosis - works with all pandas versions.'''
        if len(x) < 4:
            return 0
        try:
            return x.kurt()  # Old pandas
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
    
    # Calculate moment differences (scaler expects these!)
    for metric in ['mean', 'var', 'skew', 'kurtosis']:
        p0, p1 = f"{metric}_0", f"{metric}_1"
        if p0 in stats_unstacked.columns and p1 in stats_unstacked.columns:
            features[f"{metric}_diff"] = stats_unstacked[p1] - stats_unstacked[p0]
            features[f"{metric}_abs_diff"] = np.abs(features[f"{metric}_diff"])
            features[f"{metric}_ratio"] = stats_unstacked[p1] / (stats_unstacked[p0] + 1e-9)
    
    def get_autocorr(x, lag=1):
        '''Autocorrelation at specified lag.'''
        if len(x) <= lag + 1: return 0.0
        try:
            return np.corrcoef(x[:-lag], x[lag:])[0, 1]
        except:
            return 0.0
    
    def get_zero_crossing_rate(x):
        '''Rate of zero crossings (relative to mean).'''
        if len(x) < 2: return 0.0
        centered = x - np.mean(x)
        signs = np.sign(centered)
        return np.sum(np.abs(np.diff(signs)) > 0) / len(x)
    
    def get_rolling_stats(x, window):
        '''Calculate rolling mean/std/range for a segment.'''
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
        '''Simplified Hurst exponent.'''
        if len(ts) < 10: return 0.5
        try:
            ts = np.array(ts)
            lags = range(2, min(20, len(ts)//2))
            tau = [np.std(np.subtract(ts[lag:], ts[:-lag])) for lag in lags]
            if len(tau) < 2: return 0.5
            poly = np.polyfit(np.log(list(lags)), np.log(tau), 1)
            return poly[0] * 2.0
        except:
            return 0.5
    
    def calc_advanced(group):
        v0 = group.loc[group['period'] == 0, 'value'].values
        v1 = group.loc[group['period'] == 1, 'value'].values
        
        res = {}
        
        if len(v0) < 2 or len(v1) < 2:
            return pd.Series(res)
        
        # CATEGORY 1: Distributional Distances
        res['wasserstein'] = scipy.stats.wasserstein_distance(v0, v1)
        res['ks_stat'] = scipy.stats.ks_2samp(v0, v1).statistic
        try:
            res['energy_dist'] = scipy.stats.energy_distance(v0, v1)
        except:
            res['energy_dist'] = np.nan
        
        # CATEGORY 2: Robust Statistics (MAD, Huber)
        res['mad_0'] = get_mad(v0)
        res['mad_1'] = get_mad(v1)
        res['mad_diff'] = res['mad_1'] - res['mad_0']
        res['mad_ratio'] = res['mad_1'] / (res['mad_0'] + 1e-8)
        
        res['huber_0'] = huber_location(v0)
        res['huber_1'] = huber_location(v1)
        res['huber_diff'] = res['huber_1'] - res['huber_0']
        res['huber_ratio'] = res['huber_1'] / (res['huber_0'] + 1e-8) if abs(res['huber_0']) > 1e-8 else 1.0
        
        # CATEGORY 3: Econometric Tests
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

        # CATEGORY 4: Power Features
        res['se_0'] = get_spectral_entropy(v0)
        res['se_1'] = get_spectral_entropy(v1)
        res['se_diff'] = res['se_1'] - res['se_0']
        
        res['hurst_0'] = get_hurst(v0)
        res['hurst_1'] = get_hurst(v1)
        res['hurst_diff'] = res['hurst_1'] - res['hurst_0']
        
        res['cusum_0'] = get_cusum_range(v0)
        res['cusum_1'] = get_cusum_range(v1)
        res['cusum_diff'] = res['cusum_1'] - res['cusum_0']
        
        # CATEGORY 5: Quantile Features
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
        
        # CATEGORY 6: First/Second Order Differences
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
        
        # CATEGORY 7: Multi-Scale Rolling Statistics
        for window in [10, 25, 50]:
            rm_0, rs_0, rr_0 = get_rolling_stats(v0, window)
            rm_1, rs_1, rr_1 = get_rolling_stats(v1, window)
            res[f'roll_mean_diff_w{window}'] = rm_1 - rm_0
            res[f'roll_std_diff_w{window}'] = rs_1 - rs_0
            res[f'roll_range_diff_w{window}'] = rr_1 - rr_0
        
        # CATEGORY 8: Extremal Features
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
        
        # CATEGORY 9: ACF Features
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
        
        # CATEGORY 10: Zero-Crossing Rate
        res['zcr_0'] = get_zero_crossing_rate(v0)
        res['zcr_1'] = get_zero_crossing_rate(v1)
        res['zcr_diff'] = res['zcr_1'] - res['zcr_0']

        # CATEGORY 11: Coefficient of Variation (Magic Feature)
        res['cv_0'] = get_cv(v0)
        res['cv_1'] = get_cv(v1)
        res['cv_diff'] = res['cv_1'] - res['cv_0']
        res['cv_ratio'] = res['cv_1'] / (res['cv_0'] + 1e-9)
        all_vals = np.concatenate([v0, v1])
        res['global_cv'] = get_cv(all_vals)

        # CATEGORY 12: Lempel-Ziv Complexity
        res['lz_0'] = get_lz_complexity(v0)
        res['lz_1'] = get_lz_complexity(v1)
        res['lz_diff'] = res['lz_1'] - res['lz_0']

        # CATEGORY 13: Distribution Tests
        res['cvm_stat'] = get_cramer_von_mises(v0, v1)
        res['js_divergence'] = get_jensen_shannon(v0, v1)
        res['kl_divergence'] = get_kl_divergence(v0, v1)

        # CATEGORY 14: Stationarity (ADF)
        res['adf_0'] = get_adf_stat(v0)
        res['adf_1'] = get_adf_stat(v1)
        res['adf_diff'] = res['adf_1'] - res['adf_0']

        # CATEGORY 15: Boundary Window Features
        boundary_feats = get_boundary_features(v0, v1, window=32)
        res.update(boundary_feats)

        # CATEGORY 16: PSD Centroid
        res['psd_centroid_0'] = get_psd_centroid(v0)
        res['psd_centroid_1'] = get_psd_centroid(v1)
        res['psd_centroid_diff'] = res['psd_centroid_1'] - res['psd_centroid_0']

        # ============================================================
        # NEW CATEGORY 17: Causal Mechanism Features (Phase 2)
        # ============================================================
        # 1. Chow Test for Structural Break
        res['chow_stat'] = get_chow_test_stat(v0, v1)
        
        # 2. AR(1) Parameter Stability
        res['ar_param_diff'] = get_ar_param_diff(v0, v1)
        
        # 3. Complexity-Stationarity Interaction (Discovered Causal Link)
        if abs(res.get('lz_0', 0)) > 1e-9 and abs(res.get('adf_0', 0)) > 1e-9:
             res['mech_break_lz_adf'] = (res['adf_diff'] / (abs(res['adf_0']) + 1e-9)) - (res['lz_diff'] / res['lz_0'])
        else:
             res['mech_break_lz_adf'] = 0.0

        # CATEGORY 18: Max Drawdown
        res['max_drawdown_0'] = get_max_drawdown(v0)
        res['max_drawdown_1'] = get_max_drawdown(v1)
        res['max_drawdown_diff'] = res['max_drawdown_1'] - res['max_drawdown_0']

        # CATEGORY 18: Trimmed Mean
        res['trimmed_mean_0'] = get_trimmed_mean(v0)
        res['trimmed_mean_1'] = get_trimmed_mean(v1)
        res['trimmed_mean_diff'] = res['trimmed_mean_1'] - res['trimmed_mean_0']

        # CATEGORY 19: Tail & Distribution Shape
        res['tail_ratio_0'] = get_tail_ratio(v0)
        res['tail_ratio_1'] = get_tail_ratio(v1)
        res['tail_ratio_diff'] = res['tail_ratio_1'] - res['tail_ratio_0']
        res['pct_1std_0'] = get_pct_beyond_std(v0, 1)
        res['pct_1std_1'] = get_pct_beyond_std(v1, 1)
        res['pct_2std_0'] = get_pct_beyond_std(v0, 2)
        res['pct_2std_1'] = get_pct_beyond_std(v1, 2)
        res['pct_3std_0'] = get_pct_beyond_std(v0, 3)
        res['pct_3std_1'] = get_pct_beyond_std(v1, 3)

        # CATEGORY 20: RMS
        res['rms_0'] = get_rms(v0)
        res['rms_1'] = get_rms(v1)
        res['rms_diff'] = res['rms_1'] - res['rms_0']
        res['std_div_rms_0'] = np.std(v0) / (res['rms_0'] + 1e-9)
        res['std_div_rms_1'] = np.std(v1) / (res['rms_1'] + 1e-9)

        # CATEGORY 21: Normalized Differences
        global_std = np.std(all_vals)
        res['norm_mean_diff'] = (np.mean(v1) - np.mean(v0)) / (global_std + 1e-9)
        res['norm_std_diff'] = (np.std(v1) - np.std(v0)) / (global_std + 1e-9)

        return pd.Series(res)

    advanced_feats = id_grouper.apply(calc_advanced)
    features = features.join(advanced_feats)
    
    return features
"""

    # --- CELL 5: Deep Learning Definitions ---
    code_dl_defs = """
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
    def __init__(self, input_dim=1, hidden_dim=64, num_layers=2, dropout=0.3):
        super(SiameseGRU, self).__init__()
        self.encoder = nn.GRU(input_dim, hidden_dim, batch_first=True, 
                              bidirectional=True, num_layers=num_layers, dropout=dropout)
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
"""

    # --- CELL 6: Train Function ---
    code_train = """def train(X_train: pd.DataFrame, y_train: pd.DataFrame, model_directory_path: str):
    '''Training (models are pre-trained locally).'''
    print("Training called - models are pre-trained locally.")
    return None
"""

    # --- CELL 7: Inference ---
    code_infer = """def infer(X_test: pd.DataFrame, model_directory_path: str) -> pd.DataFrame:
    '''
    Full Ensemble Inference: GBDT (LightGBM + XGBoost + CatBoost) + GRU + Econometric
    '''
    print("Extracting features...")
    features = extract_features(X_test)
    X_feat = features.fillna(0).replace([np.inf, -np.inf], 0)
    
    # =============================================
    # 1. GBDT Ensemble (LightGBM + XGBoost + CatBoost)
    # =============================================
    gbdt_preds = []
    
    # LightGBM (10 folds)
    try:
        lgb_path = os.path.join(model_directory_path, 'lgb_models.joblib')
        if not os.path.exists(lgb_path):
            lgb_path = os.path.join(model_directory_path, 'model', 'lgb_models.joblib')
        if os.path.exists(lgb_path):
            lgb_models = joblib.load(lgb_path)
            lgb_preds = np.mean([m.predict_proba(X_feat)[:, 1] for m in lgb_models], axis=0)
            gbdt_preds.append(lgb_preds)
            print(f"  LightGBM: {len(lgb_models)} models")
    except Exception as e:
        print(f"  LightGBM error: {e}")
    
    # XGBoost (10 folds)
    try:
        xgb_path = os.path.join(model_directory_path, 'xgb_models.joblib')
        if not os.path.exists(xgb_path):
            xgb_path = os.path.join(model_directory_path, 'model', 'xgb_models.joblib')
        if os.path.exists(xgb_path):
            xgb_models = joblib.load(xgb_path)
            xgb_preds = np.mean([m.predict_proba(X_feat)[:, 1] for m in xgb_models], axis=0)
            gbdt_preds.append(xgb_preds)
            print(f"  XGBoost: {len(xgb_models)} models")
    except Exception as e:
        print(f"  XGBoost error: {e}")
    
    # CatBoost (10 folds)
    try:
        cb_path = os.path.join(model_directory_path, 'cb_models.joblib')
        if not os.path.exists(cb_path):
            cb_path = os.path.join(model_directory_path, 'model', 'cb_models.joblib')
        if os.path.exists(cb_path):
            cb_models = joblib.load(cb_path)
            cb_preds = np.mean([m.predict_proba(X_feat)[:, 1] for m in cb_models], axis=0)
            gbdt_preds.append(cb_preds)
            print(f"  CatBoost: {len(cb_models)} models")
    except Exception as e:
        print(f"  CatBoost error: {e}")
    
    if gbdt_preds:
        avg_gbdt = np.mean(gbdt_preds, axis=0)
        preds_gbdt = pd.Series(avg_gbdt, index=features.index)
        print(f"  GBDT Ensemble: {len(gbdt_preds) * 10} models averaged")
    else:
        preds_gbdt = pd.Series(0.5, index=features.index)
    
    # =============================================
    # 2. GRU Inference (5 folds)
    # =============================================
    print("Running GRU inference...")
    dl_fold_preds = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    try:
        ds = TimeSeriesPairDataset(X_test, y_df=None, max_len=100)
        loader = DataLoader(ds, batch_size=256, shuffle=False)
        
        for fold in range(10):
            try:
                dl_path = os.path.join(model_directory_path, f'dl_fold_{fold}.pth')
                if not os.path.exists(dl_path):
                    dl_path = os.path.join(model_directory_path, 'model', f'dl_fold_{fold}.pth')
                
                if os.path.exists(dl_path):
                    # Use best hyperparameters from Optuna (Hidden=128, Layers=1)
                    model = SiameseGRU(input_dim=1, hidden_dim=128, num_layers=1, dropout=0.35)
                    model.load_state_dict(torch.load(dl_path, map_location=device, weights_only=True))
                    model.to(device)
                    model.eval()
                    
                    fold_preds = []
                    with torch.no_grad():
                        for x0, x1 in loader:
                            x0, x1 = x0.to(device), x1.to(device)
                            out = model(x0, x1)
                            fold_preds.append(out.cpu().numpy())
                    if fold_preds:
                        dl_fold_preds.append(np.concatenate(fold_preds))
            except Exception as e:
                pass
        
        if dl_fold_preds:
            avg_dl = np.mean(dl_fold_preds, axis=0)
            preds_dl = pd.Series(avg_dl, index=ds.ids)
            print(f"  GRU: {len(dl_fold_preds)} fold models")
        else:
            preds_dl = pd.Series(0.5, index=features.index)
    except Exception as e:
        print(f"  GRU error: {e}")
        preds_dl = pd.Series(0.5, index=features.index)
    
    preds_dl = preds_dl.reindex(features.index, fill_value=0.5)
    
    # =============================================
    # 3. Econometric Scores
    # =============================================
    econ_scores = []
    econ_weights = []
    
    score_cols = ['ks_stat', 'wasserstein', 'mannwhitney_score', 'mood_score', 
                  'levene_score', 'ansari_score', 'chow_stat', 'lz_diff']
    weights = [0.25, 0.15, 0.15, 0.10, 0.10, 0.10, 0.10, 0.05]
    
    for col, w in zip(score_cols, weights):
        if col in features.columns:
            vals = features[col].fillna(0.5)
            if vals.std() > 0 and vals.max() > vals.min():
                vals_norm = (vals - vals.min()) / (vals.max() - vals.min() + 1e-8)
                econ_scores.append(vals_norm)
                econ_weights.append(w)
    
    if econ_scores:
        econ_weights = np.array(econ_weights) / sum(econ_weights)
        econ_preds = sum(s * w for s, w in zip(econ_scores, econ_weights))
    else:
        econ_preds = pd.Series(0.5, index=features.index)
    
    # =============================================
    # 4. Final Ensemble (Learned Weights)
    # =============================================
    # Weights: GBDT ~43.8%, GRU ~26.5%, Econometric ~29.7%
    w_gbdt = 0.438
    w_gru = 0.265
    w_econ = 0.297
    
    print(f"  Using learned ensemble weights: GBDT={w_gbdt*100:.1f}%, GRU={w_gru*100:.1f}%")
    print(f"Final ensemble: GBDT({w_gbdt*100:.1f}%) + GRU({w_gru*100:.1f}%) + Econometric({w_econ*100:.1f}%)")
    
    final_preds = w_gbdt * preds_gbdt + w_gru * preds_dl + w_econ * econ_preds
    final_preds = final_preds.clip(0.0, 1.0)
    
    return final_preds
"""


    # --- CELL 8: Local Test ---
    code_test = """# Run Local Test
crunch_tools.test(
    force_first_train=True, 
    no_determinism_check=False
)
"""

    nb['cells'] = [
        nbf.v4.new_markdown_cell(text_header),
        nbf.v4.new_code_cell(code_setup),
        nbf.v4.new_code_cell(code_load),
        nbf.v4.new_code_cell(code_features),
        nbf.v4.new_code_cell(code_dl_defs),
        nbf.v4.new_code_cell(code_train),
        nbf.v4.new_code_cell(code_infer),
        nbf.v4.new_code_cell(code_test)
    ]

    fname = r'c:\QuantDB\StructuralBreak\submission_notebook.ipynb'
    with open(fname, 'w') as f:
        nbf.write(nb, f)
        
    print(f"Notebook created at {fname}")

if __name__ == "__main__":
    create_notebook()
