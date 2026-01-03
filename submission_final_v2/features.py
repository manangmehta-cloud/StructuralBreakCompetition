"""
Enhanced Feature Engineering for Structural Break Detection

Literature-based features:
- Basic Moments (mean, var, skew, kurtosis)
- Distributional (Wasserstein, KS, Energy Distance)
- Power Features (Spectral Entropy, Hurst, CUSUM)
- Econometric Tests (Mann-Whitney, Levene, Ansari-Bradley, Mood)
- Robust Statistics (MAD, Huber M-estimator)
- NEW: Quantile Features (5%, 25%, 50%, 75%, 95%, IQR)
- NEW: Difference Features (1st/2nd order differences, trend reversals)
- NEW: Rolling Statistics (multi-scale: 10, 25, 50 windows)
- NEW: Extremal Features (max, min, range, extreme counts)
- NEW: ACF/PACF Features (lag 1, 2, 5, 10)
- NEW: Zero-Crossing Rate
"""
import pandas as pd
import numpy as np
import scipy.stats
from scipy.signal import periodogram
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import pywt

# ============================================================
# CROSS-SECTIONAL CONTAGION FEATURES (PC-Based)
# ============================================================

def get_pc_contagion_features(feature_matrix, raw_data=None, n_components=10):
    """
    Compute cluster-conditional PC1-PC5 contagion features.
    
    Strategy:
    1. Cluster series by characteristics (volatility, kurtosis, autocorrelation)
    2. Compute PC1-PC5 loadings for all series
    3. Create cluster-conditional features (PC loading ├ù is_high_break_cluster)
    
    This captures the finding that PC loading is more predictive for 
    financial-like (high-kurtosis) series.
    
    Args:
        feature_matrix: (N_series, N_features) DataFrame of extracted features
        raw_data: Optional raw time series data for computing characteristics
        n_components: Number of principal components to use (default: 10)
        
    Returns:
        DataFrame with cluster-conditional PC features
    """
    from sklearn.cluster import KMeans
    
    n_series = feature_matrix.shape[0]
    if n_series < n_components * 2:
        return pd.DataFrame(index=feature_matrix.index)
    
    # 1. Standardize features for PCA
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(feature_matrix.fillna(0).replace([np.inf, -np.inf], 0))
    
    n_comp = min(n_components, feature_matrix.shape[1], n_series - 1)
    
    # 2. Fit PCA
    pca = PCA(n_components=n_comp)
    pca.fit(X_scaled)
    loadings = pca.transform(X_scaled)  # (N_series, n_components)
    
    # ========================================
    # Series Clustering by Characteristics
    # ========================================
    # Use feature-based characteristics as proxy for financial vs non-financial
    # Key characteristics: volatility proxy, kurtosis proxy, autocorrelation proxy
    
    char_features = []
    
    # Use statistics from feature matrix as clustering basis
    if 'var_0' in feature_matrix.columns and 'kurtosis_0' in feature_matrix.columns:
        char_features.append(feature_matrix['var_0'].fillna(0))
        char_features.append(feature_matrix['kurtosis_0'].fillna(0))
    if 'acf1_0' in feature_matrix.columns:
        char_features.append(feature_matrix['acf1_0'].fillna(0))
    if 'var_diff' in feature_matrix.columns:
        char_features.append(feature_matrix['var_diff'].fillna(0).abs())
    
    # If we don't have enough, use generic features
    if len(char_features) < 2:
        # Use first few principal components as clustering basis
        char_features = [pd.Series(loadings[:, k], index=feature_matrix.index) for k in range(min(3, n_comp))]
    
    # Build clustering matrix
    char_matrix = pd.concat(char_features, axis=1).fillna(0)
    char_scaler = StandardScaler()
    char_scaled = char_scaler.fit_transform(char_matrix)
    
    # Cluster into 3 groups
    n_clusters = min(3, n_series // 50)  # At least 50 series per cluster
    n_clusters = max(2, n_clusters)
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(char_scaled)
    cluster_series = pd.Series(clusters, index=feature_matrix.index)
    
    # Identify "financial-like" cluster (highest kurtosis centroid)
    if 'kurtosis_0' in feature_matrix.columns:
        cluster_kurtosis = {}
        for c in range(n_clusters):
            mask = cluster_series == c
            cluster_kurtosis[c] = feature_matrix.loc[mask, 'kurtosis_0'].mean()
        financial_cluster = max(cluster_kurtosis, key=cluster_kurtosis.get)
    else:
        # Use highest variance cluster as proxy
        cluster_var = {}
        for c in range(n_clusters):
            mask = cluster_series == c
            cluster_var[c] = loadings[mask, 0].var()
        financial_cluster = max(cluster_var, key=cluster_var.get)
    
    # ========================================
    # Build Features
    # ========================================
    result = pd.DataFrame(index=feature_matrix.index)
    
    # PC1-PC5 loadings (absolute values)
    for k in range(min(5, n_comp)):
        result[f'pc{k+1}_loading_abs'] = np.abs(loadings[:, k])
    
    # Cluster indicator
    is_financial = (cluster_series == financial_cluster).astype(int)
    result['is_financial_cluster'] = is_financial
    result['cluster_id'] = cluster_series
    
    # Cluster-conditional PC features (PC loading ├ù is_financial)
    # These will be higher for financial series with high PC exposure
    for k in range(min(5, n_comp)):
        result[f'pc{k+1}_financial_loading'] = np.abs(loadings[:, k]) * is_financial
    
    # Combined PC1-5 loading (sum of absolute loadings)
    result['total_pc1_5_loading'] = sum(np.abs(loadings[:, k]) for k in range(min(5, n_comp)))
    result['total_pc1_5_financial'] = result['total_pc1_5_loading'] * is_financial
    
    # Regime sensitivity (difference in projections on pre vs post subspaces)
    mid = n_series // 2
    X_pre = X_scaled[:mid]
    X_post = X_scaled[mid:]
    
    n_comp_regime = min(5, n_comp, mid - 1)
    if n_comp_regime > 1:
        pca_pre = PCA(n_components=n_comp_regime)
        pca_post = PCA(n_components=n_comp_regime)
        pca_pre.fit(X_pre)
        pca_post.fit(X_post)
        
        loadings_on_pre = pca_pre.transform(X_scaled)
        loadings_on_post = pca_post.transform(X_scaled)
        regime_sensitivity = np.linalg.norm(loadings_on_post - loadings_on_pre, axis=1)
        result['regime_sensitivity'] = regime_sensitivity
        result['regime_sensitivity_financial'] = regime_sensitivity * is_financial
    
    # Reconstruction error
    X_reconstructed = pca.inverse_transform(loadings)
    per_series_recon_error = np.mean((X_scaled - X_reconstructed) ** 2, axis=1)
    result['recon_error'] = per_series_recon_error
    
    # Eigenstructure features (global)
    result['pc1_explained_var'] = pca.explained_variance_ratio_[0]
    result['top5_explained_var'] = sum(pca.explained_variance_ratio_[:min(5, n_comp)])
    
    return result


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_mad(x):
    """Median Absolute Deviation - robust measure of spread."""
    if len(x) < 2:
        return 0.0
    median = np.median(x)
    return np.median(np.abs(x - median))

def huber_location(x, delta=1.345):
    """
    Huber M-estimator for robust location.
    delta=1.345 gives 95% efficiency on normal data.
    """
    if len(x) < 2:
        return np.mean(x) if len(x) > 0 else 0.0
    try:
        from scipy.optimize import minimize_scalar
        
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

def get_spectral_entropy(x, sf=1.0):
    """Spectral entropy from power spectral density."""
    if len(x) < 2: return 0
    _, psd = periodogram(x, sf)
    psd_norm = psd / (psd.sum() + 1e-9)
    se = -np.sum(psd_norm * np.log2(psd_norm + 1e-9))
    return se

def get_hurst(ts):
    """Simplified R/S analysis for Hurst exponent."""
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

def get_cusum_range(x):
    """CUSUM statistic: range of cumulative sum of centered data."""
    if len(x) < 2: return 0
    centered = x - np.mean(x)
    cs = np.cumsum(centered)
    return np.max(cs) - np.min(cs)

def get_autocorr(x, lag=1):
    """Autocorrelation at specified lag."""
    if len(x) <= lag + 1: return 0.0
    try:
        return np.corrcoef(x[:-lag], x[lag:])[0, 1]
    except:
        return 0.0

def get_zero_crossing_rate(x):
    """Rate of zero crossings (relative to mean)."""
    if len(x) < 2: return 0.0
    centered = x - np.mean(x)
    signs = np.sign(centered)
    return np.sum(np.abs(np.diff(signs)) > 0) / len(x)

def get_rolling_stats(x, window):
    """Calculate rolling mean and std for a segment."""
    if len(x) < window:
        return np.mean(x), np.std(x), np.max(x) - np.min(x)
    
    # Use stride trick for efficiency
    shape = x.shape[:-1] + (x.shape[-1] - window + 1, window)
    strides = x.strides + (x.strides[-1],)
    rolling = np.lib.stride_tricks.as_strided(x, shape=shape, strides=strides)
    
    roll_mean = np.mean(rolling, axis=1).mean()  # Average of rolling means
    roll_std = np.std(rolling, axis=1).mean()    # Average of rolling stds
    roll_range = np.ptp(rolling, axis=1).mean()  # Average of rolling ranges
    
    return roll_mean, roll_std, roll_range

def get_chow_test_stat(y1, y2):
    """
    Calculate Chow Test statistic for structural break.
    Tests if coefficients in linear model y = ax + b are different between y1 and y2.
    Simplified: Tests equality of means/variances (Pooled vs Separate).
    F = ((RSS_p - (RSS_1 + RSS_2)) / k) / ((RSS_1 + RSS_2) / (N_1 + N_2 - 2k))
    Using simple mean model (k=1) for speed.
    """
    if len(y1) < 2 or len(y2) < 2: return 0.0
    
    # Combined data
    y_pool = np.concatenate([y1, y2])
    
    # Residual Sum of Squares (RSS)
    # Model: y = mean (k=1 param)
    rss_pool = np.sum((y_pool - np.mean(y_pool))**2)
    rss_1 = np.sum((y1 - np.mean(y1))**2)
    rss_2 = np.sum((y2 - np.mean(y2))**2)
    
    n1, n2 = len(y1), len(y2)
    k = 1 # Number of parameters (intercept only)
    
    # Avoid division by zero
    denom = (rss_1 + rss_2) / (n1 + n2 - 2*k)
    if denom < 1e-9: return 0.0
    
    numerator = (rss_pool - (rss_1 + rss_2)) / k
    f_stat = numerator / denom
    return f_stat

def get_ar_param_diff(y1, y2):
    """
    Difference in AR(1) coefficient between two segments.
    Model: y_t = alpha + beta * y_{t-1} + e
    Returns: abs(beta_2 - beta_1)
    """
    def fit_ar1(y):
        if len(y) < 3: return 0.0
        # OLS of y[1:] on y[:-1]
        X = y[:-1]
        Y = y[1:]
        # Centering for faster calc (ignore intercept)
        X_c = X - np.mean(X)
        Y_c = Y - np.mean(Y)
        denom = np.sum(X_c**2)
        if denom < 1e-9: return 0.0
        beta = np.sum(X_c * Y_c) / denom
        return beta
        
    b1 = fit_ar1(y1)
    b2 = fit_ar1(y2)
    return float(np.abs(b2 - b1))

# ============================================================
# ADVANCED FEATURES FOR SUBTLE BREAK DETECTION
# EVT, Quantile Regression, Copula-based
# ============================================================

def get_evt_features(x):
    """
    Extreme Value Theory features for tail behavior.
    Returns dict with tail index, return levels, extreme gaps.
    """
    if len(x) < 20:
        return {'gev_shape': 0, 'tail_index': 0, 'return_level_10': 0, 
                'return_level_50': 0, 'extreme_gap_ratio': 0}
    
    try:
        # Block maxima approach: use raw extremes
        sorted_x = np.sort(x)
        n = len(sorted_x)
        
        # GEV shape parameter estimation (method of moments approximation)
        # Use L-moments for robustness
        mean_x = np.mean(x)
        std_x = np.std(x)
        skew_x = scipy.stats.skew(x)
        
        # Approximate GEV shape from skewness (negative skew = negative shape = bounded upper tail)
        # Shape parameter ╬╛ Γëê 7.8590 * skewness^2 - 2.9554 * skewness (approximation)
        gev_shape = 0.28 * skew_x  # Simplified approximation
        
        # Tail index (inverse of shape for heavy tails)
        tail_index = 1 / (abs(gev_shape) + 0.01)  # Avoid division by zero
        
        # Return levels: estimate extreme quantiles
        q99 = np.percentile(x, 99)
        q95 = np.percentile(x, 95)
        q01 = np.percentile(x, 1)
        q05 = np.percentile(x, 5)
        
        # Return level proxy (extrapolated extreme)
        # 10-period: approximately Q99.9
        return_level_10 = q99 + 0.5 * (q99 - q95)
        # 50-period: approximately Q99.98
        return_level_50 = q99 + 1.5 * (q99 - q95)
        
        # Extreme gap ratio: how extreme is the max relative to distribution
        iqr = np.percentile(x, 75) - np.percentile(x, 25)
        if iqr < 1e-9:
            extreme_gap_ratio = 0
        else:
            extreme_gap_ratio = (np.max(x) - q99) / iqr
        
        return {
            'gev_shape': float(gev_shape),
            'tail_index': float(tail_index),
            'return_level_10': float(return_level_10),
            'return_level_50': float(return_level_50),
            'extreme_gap_ratio': float(extreme_gap_ratio)
        }
    except:
        return {'gev_shape': 0, 'tail_index': 0, 'return_level_10': 0, 
                'return_level_50': 0, 'extreme_gap_ratio': 0}

def get_quantile_regression_slopes(x):
    """
    Quantile regression slopes at different quantiles.
    Captures asymmetric trends in different parts of distribution.
    """
    if len(x) < 10:
        return {'qreg_10': 0, 'qreg_25': 0, 'qreg_50': 0, 'qreg_75': 0, 'qreg_90': 0}
    
    try:
        # Time index
        t = np.arange(len(x))
        
        # Simple quantile regression: fit line through quantile of rolling windows
        # Approximation: use windowed quantiles and fit slope
        window = max(5, len(x) // 10)
        n_windows = len(x) // window
        
        if n_windows < 3:
            # Fallback: just use overall quantile minus first half quantile
            half = len(x) // 2
            slopes = {}
            for q, name in [(0.10, 'qreg_10'), (0.25, 'qreg_25'), (0.50, 'qreg_50'), 
                           (0.75, 'qreg_75'), (0.90, 'qreg_90')]:
                q1 = np.percentile(x[:half], q * 100)
                q2 = np.percentile(x[half:], q * 100)
                slopes[name] = float(q2 - q1)  # Change in quantile
            return slopes
        
        # Compute quantiles in each window
        slopes = {}
        for q, name in [(0.10, 'qreg_10'), (0.25, 'qreg_25'), (0.50, 'qreg_50'), 
                       (0.75, 'qreg_75'), (0.90, 'qreg_90')]:
            window_quantiles = []
            window_times = []
            for i in range(n_windows):
                start = i * window
                end = start + window
                window_quantiles.append(np.percentile(x[start:end], q * 100))
                window_times.append((start + end) / 2)
            
            # Fit linear slope
            if len(window_quantiles) >= 2:
                slope = np.polyfit(window_times, window_quantiles, 1)[0]
                slopes[name] = float(slope)
            else:
                slopes[name] = 0.0
        
        return slopes
    except:
        return {'qreg_10': 0, 'qreg_25': 0, 'qreg_50': 0, 'qreg_75': 0, 'qreg_90': 0}

def get_copula_features(x1, x2):
    """
    Copula-based dependency features between two segments.
    Captures changes in correlation structure.
    """
    if len(x1) < 5 or len(x2) < 5:
        return {'kendall_tau': 0, 'spearman_rho': 0, 'tail_dep_upper': 0, 
                'tail_dep_lower': 0, 'rank_corr_diff': 0}
    
    try:
        # Kendall's tau for each segment (autocorrelation as dependency)
        # Use lagged values within segment
        tau1 = scipy.stats.kendalltau(x1[:-1], x1[1:])[0] if len(x1) > 2 else 0
        tau2 = scipy.stats.kendalltau(x2[:-1], x2[1:])[0] if len(x2) > 2 else 0
        
        # Spearman's rho
        rho1 = scipy.stats.spearmanr(x1[:-1], x1[1:])[0] if len(x1) > 2 else 0
        rho2 = scipy.stats.spearmanr(x2[:-1], x2[1:])[0] if len(x2) > 2 else 0
        
        # Handle NaN
        tau1 = 0 if np.isnan(tau1) else tau1
        tau2 = 0 if np.isnan(tau2) else tau2
        rho1 = 0 if np.isnan(rho1) else rho1
        rho2 = 0 if np.isnan(rho2) else rho2
        
        # Tail dependence coefficient (empirical approximation)
        # Upper tail: P(X2 > Q95 | X1 > Q95) / P(X1 > Q95)
        def empirical_tail_dep(x, threshold_pct=90):
            if len(x) < 10:
                return 0
            x_lag = x[:-1]
            x_lead = x[1:]
            q = np.percentile(x, threshold_pct)
            above = x_lag > q
            if above.sum() < 2:
                return 0
            joint_above = (x_lag > q) & (x_lead > q)
            return joint_above.sum() / above.sum()
        
        tail_dep_upper_1 = empirical_tail_dep(x1, 90)
        tail_dep_upper_2 = empirical_tail_dep(x2, 90)
        tail_dep_lower_1 = empirical_tail_dep(-x1, 90)  # Lower tail via negation
        tail_dep_lower_2 = empirical_tail_dep(-x2, 90)
        
        return {
            'kendall_tau': float(tau2 - tau1),
            'spearman_rho': float(rho2 - rho1),
            'tail_dep_upper': float(tail_dep_upper_2 - tail_dep_upper_1),
            'tail_dep_lower': float(tail_dep_lower_2 - tail_dep_lower_1),
            'rank_corr_diff': float((tau2 + rho2) / 2 - (tau1 + rho1) / 2)
        }
    except:
        return {'kendall_tau': 0, 'spearman_rho': 0, 'tail_dep_upper': 0, 
                'tail_dep_lower': 0, 'rank_corr_diff': 0}

def get_wavelet_features(x, wavelet='db4'):
    """
    Wavelet decomposition features using PyWavelets.
    Captures multi-scale structure changes.
    
    Args:
        x: Time series array
        wavelet: Wavelet type (default 'db4' - Daubechies 4)
        
    Returns:
        Dictionary of wavelet features
    """
    if len(x) < 16:
        return {
            'wavelet_approx_energy': 0, 'wavelet_approx_var': 0, 'wavelet_approx_mean': 0,
            'wavelet_detail_d2_energy': 0, 'wavelet_detail_d2_var': 0, 'wavelet_detail_d2_mean': 0,
            'wavelet_detail_d1_energy': 0, 'wavelet_detail_d1_var': 0, 'wavelet_detail_d1_mean': 0,
            'wavelet_approx_energy_ratio': 0, 'wavelet_detail_d2_energy_ratio': 0, 
            'wavelet_detail_d1_energy_ratio': 0
        }
    
    try:
        # Perform 2-level wavelet decomposition
        coeffs = pywt.wavedec(x, wavelet, level=2)
        # coeffs = [cA2, cD2, cD1] (approximation level 2, detail level 2, detail level 1)
        
        cA2 = coeffs[0]  # Approximation (low frequency trend)
        cD2 = coeffs[1]  # Detail level 2 (medium frequency)
        cD1 = coeffs[2]  # Detail level 1 (high frequency)
        
        # Energy features
        total_energy = np.sum(x ** 2) + 1e-9
        approx_energy = np.sum(cA2 ** 2)
        detail2_energy = np.sum(cD2 ** 2)
        detail1_energy = np.sum(cD1 ** 2)
        
        return {
            'wavelet_approx_energy': float(approx_energy),
            'wavelet_approx_var': float(np.var(cA2)),
            'wavelet_approx_mean': float(np.mean(cA2)),
            'wavelet_detail_d2_energy': float(detail2_energy),
            'wavelet_detail_d2_var': float(np.var(cD2)),
            'wavelet_detail_d2_mean': float(np.mean(cD2)),
            'wavelet_detail_d1_energy': float(detail1_energy),
            'wavelet_detail_d1_var': float(np.var(cD1)),
            'wavelet_detail_d1_mean': float(np.mean(cD1)),
            'wavelet_approx_energy_ratio': float(approx_energy / total_energy),
            'wavelet_detail_d2_energy_ratio': float(detail2_energy / total_energy),
            'wavelet_detail_d1_energy_ratio': float(detail1_energy / total_energy)
        }
    except:
        return {
            'wavelet_approx_energy': 0, 'wavelet_approx_var': 0, 'wavelet_approx_mean': 0,
            'wavelet_detail_d2_energy': 0, 'wavelet_detail_d2_var': 0, 'wavelet_detail_d2_mean': 0,
            'wavelet_detail_d1_energy': 0, 'wavelet_detail_d1_var': 0, 'wavelet_detail_d1_mean': 0,
            'wavelet_approx_energy_ratio': 0, 'wavelet_detail_d2_energy_ratio': 0, 
            'wavelet_detail_d1_energy_ratio': 0
        }

# ============================================================
# NEW FEATURES FROM JULIAN MUKAJ (6th Place, 89.47% AUC)
# ============================================================

def get_cv(x):
    """Coefficient of Variation - 'magic feature' for regime gating."""
    if len(x) < 2:
        return 0.0
    return np.std(x) / (np.abs(np.mean(x)) + 1e-9)

def get_lz_complexity(x):
    """Lempel-Ziv complexity via compression ratio."""
    import zlib
    if len(x) < 10:
        return 0.5
    try:
        # Quantize to bytes for compression
        quantized = np.round(x * 1000).astype(np.int16).tobytes()
        compressed = zlib.compress(quantized, level=9)
        return len(compressed) / len(quantized)
    except:
        return 0.5

def get_cramer_von_mises(v0, v1):
    """Cramer-von-Mises test - more powerful than KS for heavy tails."""
    if len(v0) < 5 or len(v1) < 5:
        return 0.0
    try:
        result = scipy.stats.cramervonmises_2samp(v0, v1)
        return result.statistic
    except:
        return 0.0

def get_jensen_shannon(v0, v1, bins=50):
    """Jensen-Shannon divergence - symmetric KL divergence."""
    if len(v0) < 10 or len(v1) < 10:
        return 0.0
    try:
        from scipy.spatial.distance import jensenshannon
        # Create shared bins
        all_vals = np.concatenate([v0, v1])
        bin_edges = np.linspace(np.min(all_vals), np.max(all_vals), bins + 1)
        hist0, _ = np.histogram(v0, bins=bin_edges, density=True)
        hist1, _ = np.histogram(v1, bins=bin_edges, density=True)
        return jensenshannon(hist0 + 1e-10, hist1 + 1e-10)
    except:
        return 0.0

def get_kl_divergence(v0, v1, bins=20):
    """Quantile-based KL divergence."""
    if len(v0) < 10 or len(v1) < 10:
        return 0.0
    try:
        from scipy.stats import entropy
        all_vals = np.concatenate([v0, v1])
        bin_edges = np.linspace(np.min(all_vals), np.max(all_vals), bins + 1)
        hist0, _ = np.histogram(v0, bins=bin_edges, density=True)
        hist1, _ = np.histogram(v1, bins=bin_edges, density=True)
        # Symmetrized
        kl_01 = entropy(hist0 + 1e-10, hist1 + 1e-10)
        kl_10 = entropy(hist1 + 1e-10, hist0 + 1e-10)
        return (kl_01 + kl_10) / 2
    except:
        return 0.0

def get_adf_stat(x):
    """Augmented Dickey-Fuller test statistic for stationarity."""
    if len(x) < 20:
        return 0.0
    try:
        from statsmodels.tsa.stattools import adfuller
        result = adfuller(x, maxlag=min(10, len(x)//5), autolag=None)
        return result[0]  # Test statistic
    except:
        return 0.0

def get_psd_centroid(x):
    """Power spectral density centroid - frequency domain feature."""
    if len(x) < 10:
        return 0.0
    try:
        from scipy.signal import welch
        f, psd = welch(x, fs=1.0, nperseg=min(256, len(x)))
        return np.sum(f * psd) / (np.sum(psd) + 1e-10)
    except:
        return 0.0

def get_max_drawdown(x):
    """Maximum drawdown - peak-to-trough decline."""
    if len(x) < 2:
        return 0.0
    cummax = np.maximum.accumulate(x)
    drawdown = cummax - x
    return np.max(drawdown)

def get_trimmed_mean(x, trim_pct=0.1):
    """Trimmed mean - robust to outliers."""
    if len(x) < 5:
        return np.mean(x)
    try:
        from scipy.stats import trim_mean
        return trim_mean(x, trim_pct)
    except:
        return np.mean(x)

def get_boundary_features(v0, v1, window=32):
    """Features from the boundary transition zone (┬▒32 frames around breakpoint)."""
    if len(v0) < window or len(v1) < window:
        return {
            'boundary_mean_diff': 0.0,
            'boundary_std_diff': 0.0,
            'boundary_slope_pre': 0.0,
            'boundary_slope_post': 0.0
        }
    
    # Pre-boundary (last 'window' points before break)
    pre_boundary = v0[-window:]
    # Post-boundary (first 'window' points after break)
    post_boundary = v1[:window]
    
    return {
        'boundary_mean_diff': np.mean(post_boundary) - np.mean(pre_boundary),
        'boundary_std_diff': np.std(post_boundary) - np.std(pre_boundary),
        'boundary_slope_pre': (pre_boundary[-1] - pre_boundary[0]) / window if len(pre_boundary) > 1 else 0,
        'boundary_slope_post': (post_boundary[-1] - post_boundary[0]) / window if len(post_boundary) > 1 else 0
    }

# ============================================================
# NEW FEATURES FROM PASTEBIN (Polars Implementation)
# ============================================================

def get_pct_beyond_std(x, n_std=1):
    """Percentage of values beyond n standard deviations."""
    if len(x) < 3:
        return 0.0
    mean, std = np.mean(x), np.std(x)
    return np.mean(np.abs(x - mean) > n_std * std)

def get_tail_ratio(x):
    """Tail ratio: (q95-q05) / IQR - measures tail heaviness."""
    if len(x) < 10:
        return 1.0
    q05, q25, q75, q95 = np.quantile(x, [0.05, 0.25, 0.75, 0.95])
    iqr = q75 - q25
    return (q95 - q05) / (iqr + 1e-9)

def get_rms(x):
    """Root Mean Square - signal energy measure."""
    if len(x) < 1:
        return 0.0
    return np.sqrt(np.mean(x ** 2))

def get_wavelet_features(x, wavelet='db4', level=2):
    """
    Compute wavelet energy and entropy at different scales.
    Captures localized frequency changes (structural breaks).
    Using fixed level=2 to ensure consistent feature names across all series.
    """
    if len(x) < 20:
        return {}
    
    try:
        # Decompose
        # level=None automatically picks max level
        coeffs = pywt.wavedec(x, wavelet, mode='per', level=level)
        
        features = {}
        total_energy = 0
        
        # Approximation (Low freq) -> Coefficients[0]
        # Details (High freq) -> Coefficients[1:]
        
        # Energy and Variance per level
        for i, c in enumerate(coeffs):
             # i=0 is Approx, i=1 is Detail Level n, i=2 is Detail Level n-1...
             name = 'approx' if i == 0 else f'detail_d{len(coeffs)-i}'
             
             energy = np.sum(c**2)
             var = np.var(c)
             total_energy += energy
             
             features[f'wavelet_{name}_energy'] = energy
             features[f'wavelet_{name}_var'] = var
             features[f'wavelet_{name}_mean'] = np.mean(c)
        
        # Relative Energy (Energy Distribution) per level
        if total_energy > 0:
             for i, c in enumerate(coeffs):
                 name = 'approx' if i == 0 else f'detail_d{len(coeffs)-i}'
                 features[f'wavelet_{name}_energy_ratio'] = features[f'wavelet_{name}_energy'] / total_energy
                 
        return features
    except:
        return {}


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    '''
    Extract comprehensive statistical features comparing pre/post segments.
    
    Returns DataFrame with ~74 features per series.
    '''
    # Group by ID (handle index vs column)
    if 'id' in df.columns:
        id_grouper = df.groupby('id')
        group_keys = ['id', 'period']
    else:
        id_grouper = df.groupby(level='id')
        group_keys = [pd.Grouper(level='id'), 'period']
        
    print("Aggregating moments...")
    grouped = df.groupby(group_keys)['value']
    
    # Basic Stats
    stats = grouped.agg([
        'mean', 'var', 'skew', 
        lambda x: scipy.stats.kurtosis(x, fisher=True)
    ]).rename(columns={'<lambda_0>': 'kurtosis'})
    
    stats_unstacked = stats.unstack(level='period')
    stats_unstacked.columns = [f"{col}_{period}" for col, period in stats_unstacked.columns]
    
    features = pd.DataFrame(index=stats_unstacked.index)
    
    # Basic moment differences
    for metric in ['mean', 'var', 'skew', 'kurtosis']:
        p0, p1 = f"{metric}_0", f"{metric}_1"
        if p0 in stats_unstacked and p1 in stats_unstacked:
            features[f"{metric}_diff"] = stats_unstacked[p1] - stats_unstacked[p0]
            features[f"{metric}_abs_diff"] = np.abs(features[f"{metric}_diff"])
            features[f"{metric}_ratio"] = stats_unstacked[p1] / (stats_unstacked[p0] + 1e-9)
            
    # Advanced Features (per-group calculation)
    print("Calculating advanced features (Distances, Hurst, Entropy, CUSUM)...")
    print("Calculating NEW features (Quantiles, Rolling, ACF, Extremal, ZCR)...")
    
    def calc_all_features(group):
        v0 = group.loc[group['period'] == 0, 'value'].values
        v1 = group.loc[group['period'] == 1, 'value'].values
        
        res = {}
        
        # Skip if either segment is empty
        if len(v0) < 2 or len(v1) < 2:
            # Return NaNs for all features
            return pd.Series(res)
        
        # ============================================================
        # CATEGORY 1: Distributional Distance Features
        # ============================================================
        res['wasserstein'] = scipy.stats.wasserstein_distance(v0, v1)
        res['ks_stat'] = scipy.stats.ks_2samp(v0, v1).statistic
        try:
            res['energy_dist'] = scipy.stats.energy_distance(v0, v1)
        except:
            res['energy_dist'] = np.nan
            
        # ============================================================
        # CATEGORY 2: Robust Statistics (MAD, Huber)
        # ============================================================
        res['mad_0'] = get_mad(v0)
        res['mad_1'] = get_mad(v1)
        res['mad_diff'] = res['mad_1'] - res['mad_0']
        res['mad_ratio'] = res['mad_1'] / (res['mad_0'] + 1e-8)
        
        res['huber_0'] = huber_location(v0)
        res['huber_1'] = huber_location(v1)
        res['huber_diff'] = res['huber_1'] - res['huber_0']
        res['huber_ratio'] = res['huber_1'] / (res['huber_0'] + 1e-8) if abs(res['huber_0']) > 1e-8 else 1.0
        
        # ============================================================
        # CATEGORY 3: Econometric Tests (1 - p_value scores)
        # ============================================================
        try:
            _, pval = scipy.stats.mannwhitneyu(v0, v1, alternative='two-sided')
            res['mannwhitney_score'] = 1 - pval
        except:
            res['mannwhitney_score'] = 0.5
            
        try:
            _, pval = scipy.stats.levene(v0, v1)
            res['levene_score'] = 1 - pval
        except:
            res['levene_score'] = 0.5
            
        try:
            _, pval = scipy.stats.ansari(v0, v1)
            res['ansari_score'] = 1 - pval
        except:
            res['ansari_score'] = 0.5
            
        try:
            _, pval, _, _ = scipy.stats.median_test(v0, v1)
            res['mood_score'] = 1 - pval
        except:
            res['mood_score'] = 0.5
        
        # ============================================================
        # CATEGORY 4: Power Features (Spectral, Hurst, CUSUM)
        # ============================================================
        res['se_0'] = get_spectral_entropy(v0)
        res['se_1'] = get_spectral_entropy(v1)
        res['se_diff'] = res['se_1'] - res['se_0']
        
        res['hurst_0'] = get_hurst(v0)
        res['hurst_1'] = get_hurst(v1)
        res['hurst_diff'] = res['hurst_1'] - res['hurst_0']
        
        res['cusum_0'] = get_cusum_range(v0)
        res['cusum_1'] = get_cusum_range(v1)
        res['cusum_diff'] = res['cusum_1'] - res['cusum_0']
        
        # ============================================================
        # NEW CATEGORY 5: Quantile Features (Robust to heavy tails)
        # ============================================================
        quantiles = [0.05, 0.25, 0.5, 0.75, 0.95]
        for q in quantiles:
            q_name = f"q{int(q*100)}"
            res[f'{q_name}_0'] = np.quantile(v0, q)
            res[f'{q_name}_1'] = np.quantile(v1, q)
            res[f'{q_name}_diff'] = res[f'{q_name}_1'] - res[f'{q_name}_0']
        
        # IQR (Interquartile Range)
        iqr_0 = np.quantile(v0, 0.75) - np.quantile(v0, 0.25)
        iqr_1 = np.quantile(v1, 0.75) - np.quantile(v1, 0.25)
        res['iqr_0'] = iqr_0
        res['iqr_1'] = iqr_1
        res['iqr_diff'] = iqr_1 - iqr_0
        res['iqr_ratio'] = iqr_1 / (iqr_0 + 1e-8)
        
        # ============================================================
        # NEW CATEGORY 6: First/Second Order Differences
        # ============================================================
        diff1_0 = np.diff(v0)
        diff1_1 = np.diff(v1)
        
        res['diff1_mean_0'] = np.mean(diff1_0) if len(diff1_0) > 0 else 0
        res['diff1_mean_1'] = np.mean(diff1_1) if len(diff1_1) > 0 else 0
        res['diff1_mean_diff'] = res['diff1_mean_1'] - res['diff1_mean_0']
        
        res['diff1_std_0'] = np.std(diff1_0) if len(diff1_0) > 0 else 0
        res['diff1_std_1'] = np.std(diff1_1) if len(diff1_1) > 0 else 0
        res['diff1_std_diff'] = res['diff1_std_1'] - res['diff1_std_0']
        
        # Second differences (acceleration)
        diff2_0 = np.diff(v0, n=2) if len(v0) > 2 else np.array([0])
        diff2_1 = np.diff(v1, n=2) if len(v1) > 2 else np.array([0])
        
        res['diff2_mean_diff'] = np.mean(diff2_1) - np.mean(diff2_0)
        res['diff2_std_diff'] = np.std(diff2_1) - np.std(diff2_0)
        
        # Trend reversals (sign changes in first difference)
        if len(diff1_0) > 1 and len(diff1_1) > 1:
            sign_changes_0 = np.sum(np.abs(np.diff(np.sign(diff1_0))) > 0)
            sign_changes_1 = np.sum(np.abs(np.diff(np.sign(diff1_1))) > 0)
            res['trend_reversals_diff'] = sign_changes_1 - sign_changes_0
        else:
            res['trend_reversals_diff'] = 0
        
        # ============================================================
        # NEW CATEGORY 7: Multi-Scale Rolling Statistics
        # ============================================================
        for window in [10, 25, 50]:
            rm_0, rs_0, rr_0 = get_rolling_stats(v0, window)
            rm_1, rs_1, rr_1 = get_rolling_stats(v1, window)
            
            res[f'roll_mean_diff_w{window}'] = rm_1 - rm_0
            res[f'roll_std_diff_w{window}'] = rs_1 - rs_0
            res[f'roll_range_diff_w{window}'] = rr_1 - rr_0
        
        # ============================================================
        # NEW CATEGORY 8: Extremal Features
        # ============================================================
        res['max_0'] = np.max(v0)
        res['max_1'] = np.max(v1)
        res['max_diff'] = res['max_1'] - res['max_0']
        
        res['min_0'] = np.min(v0)
        res['min_1'] = np.min(v1)
        res['min_diff'] = res['min_1'] - res['min_0']
        
        res['range_0'] = res['max_0'] - res['min_0']
        res['range_1'] = res['max_1'] - res['min_1']
        res['range_diff'] = res['range_1'] - res['range_0']
        
        # Extreme value counts (beyond 2 std from global mean)
        global_mean = np.mean(np.concatenate([v0, v1]))
        global_std = np.std(np.concatenate([v0, v1]))
        threshold = 2 * global_std
        
        extreme_count_0 = np.sum(np.abs(v0 - global_mean) > threshold) / len(v0)
        extreme_count_1 = np.sum(np.abs(v1 - global_mean) > threshold) / len(v1)
        res['extreme_rate_diff'] = extreme_count_1 - extreme_count_0
        
        # ============================================================
        # NEW CATEGORY 9: ACF/PACF Features at multiple lags
        # ============================================================
        for lag in [1, 2, 5, 10]:
            acf_0 = get_autocorr(v0, lag)
            acf_1 = get_autocorr(v1, lag)
            res[f'acf_lag{lag}_diff'] = acf_1 - acf_0
        
        # Volatility clustering (autocorrelation of squared returns)
        if len(diff1_0) > 10 and len(diff1_1) > 10:
            sq_ret_0 = diff1_0 ** 2
            sq_ret_1 = diff1_1 ** 2
            vol_acf_0 = get_autocorr(sq_ret_0, lag=1)
            vol_acf_1 = get_autocorr(sq_ret_1, lag=1)
            res['vol_clustering_diff'] = vol_acf_1 - vol_acf_0
        else:
            res['vol_clustering_diff'] = 0
        
        # ============================================================
        # NEW CATEGORY 10: Zero-Crossing Rate
        # ============================================================
        res['zcr_0'] = get_zero_crossing_rate(v0)
        res['zcr_1'] = get_zero_crossing_rate(v1)
        res['zcr_diff'] = res['zcr_1'] - res['zcr_0']

        # ============================================================
        # NEW CATEGORY 11: Coefficient of Variation (Magic Feature)
        # ============================================================
        res['cv_0'] = get_cv(v0)
        res['cv_1'] = get_cv(v1)
        res['cv_diff'] = res['cv_1'] - res['cv_0']
        res['cv_ratio'] = res['cv_1'] / (res['cv_0'] + 1e-9)
        
        # Global CV for regime gating
        all_vals = np.concatenate([v0, v1])
        res['global_cv'] = get_cv(all_vals)
        
        # ============================================================
        # NEW CATEGORY 12: Lempel-Ziv Complexity (Compression)
        # ============================================================
        res['lz_0'] = get_lz_complexity(v0)
        res['lz_1'] = get_lz_complexity(v1)
        res['lz_diff'] = res['lz_1'] - res['lz_0']
        
        # ============================================================
        # NEW CATEGORY 13: Distribution Tests (CvM, JS, KL)
        # ============================================================
        res['cvm_stat'] = get_cramer_von_mises(v0, v1)
        res['js_divergence'] = get_jensen_shannon(v0, v1)
        res['kl_divergence'] = get_kl_divergence(v0, v1)
        
        # ============================================================
        # NEW CATEGORY 14: Stationarity (ADF)
        # ============================================================
        res['adf_0'] = get_adf_stat(v0)
        res['adf_1'] = get_adf_stat(v1)
        res['adf_diff'] = res['adf_1'] - res['adf_0']
        
        # ============================================================
        # NEW CATEGORY 15: Boundary Window Features
        # ============================================================
        boundary_feats = get_boundary_features(v0, v1, window=32)
        res.update(boundary_feats)
        
        # ============================================================
        # NEW CATEGORY 16: Spectral (PSD Centroid)
        # ============================================================
        res['psd_centroid_0'] = get_psd_centroid(v0)
        res['psd_centroid_1'] = get_psd_centroid(v1)
        res['psd_centroid_diff'] = res['psd_centroid_1'] - res['psd_centroid_0']
        
        # ============================================================
        # NEW CATEGORY 17: Causal Mechanism Features (Phase 2)
        # ============================================================
        # 1. Chow Test for Structural Break (Mean/Variance Stability)
        res['chow_stat'] = get_chow_test_stat(v0, v1)
        
        # 2. AR(1) Parameter Stability (Persistence Change)
        res['ar_param_diff'] = get_ar_param_diff(v0, v1)
        
        # 3. Complexity-Stationarity Interaction (Discovered Causal Link)
        # If LZ and ADF are linked, a divergence might indicate a break
        # We normalize specific to this series
        if abs(res['lz_0']) > 1e-9:
            res['mech_break_lz_adf'] = (res['adf_diff'] / (abs(res['adf_0']) + 1e-9)) - (res['lz_diff'] / res['lz_0'])
        else:
            res['mech_break_lz_adf'] = 0.0
            
        
        # ============================================================
        # NEW CATEGORY 17: Path Features (Drawdown)
        # ============================================================
        res['max_drawdown_0'] = get_max_drawdown(v0)
        res['max_drawdown_1'] = get_max_drawdown(v1)
        res['max_drawdown_diff'] = res['max_drawdown_1'] - res['max_drawdown_0']
        
        # ============================================================
        # NEW CATEGORY 18: Robust Central Tendency
        # ============================================================
        res['trimmed_mean_0'] = get_trimmed_mean(v0)
        res['trimmed_mean_1'] = get_trimmed_mean(v1)
        res['trimmed_mean_diff'] = res['trimmed_mean_1'] - res['trimmed_mean_0']
        
        # ============================================================
        # NEW CATEGORY 19: Tail & Distribution Shape
        # ============================================================
        res['tail_ratio_0'] = get_tail_ratio(v0)
        res['tail_ratio_1'] = get_tail_ratio(v1)
        res['tail_ratio_diff'] = res['tail_ratio_1'] - res['tail_ratio_0']
        
        res['pct_1std_0'] = get_pct_beyond_std(v0, 1)
        res['pct_1std_1'] = get_pct_beyond_std(v1, 1)
        res['pct_2std_0'] = get_pct_beyond_std(v0, 2)
        res['pct_2std_1'] = get_pct_beyond_std(v1, 2)
        res['pct_3std_0'] = get_pct_beyond_std(v0, 3)
        res['pct_3std_1'] = get_pct_beyond_std(v1, 3)
        
        # ============================================================
        # NEW CATEGORY 20: Signal Energy (RMS)
        # ============================================================
        res['rms_0'] = get_rms(v0)
        res['rms_1'] = get_rms(v1)
        res['rms_diff'] = res['rms_1'] - res['rms_0']
        res['std_div_rms_0'] = np.std(v0) / (res['rms_0'] + 1e-9)
        res['std_div_rms_1'] = np.std(v1) / (res['rms_1'] + 1e-9)
        
        # ============================================================
        # NEW CATEGORY 21: Normalized Differences (Context-Aware)
        # ============================================================
        global_std = np.std(all_vals)
        res['norm_mean_diff'] = (np.mean(v1) - np.mean(v0)) / (global_std + 1e-9)
        res['norm_std_diff'] = (np.std(v1) - np.std(v0)) / (global_std + 1e-9)

        # ============================================================
        # NEW CATEGORY 22: Extreme Value Theory (EVT) Features
        # ============================================================
        evt_0 = get_evt_features(v0)
        evt_1 = get_evt_features(v1)
        
        res['gev_shape_0'] = evt_0['gev_shape']
        res['gev_shape_1'] = evt_1['gev_shape']
        res['gev_shape_diff'] = evt_1['gev_shape'] - evt_0['gev_shape']
        
        res['tail_index_0'] = evt_0['tail_index']
        res['tail_index_1'] = evt_1['tail_index']
        res['tail_index_diff'] = evt_1['tail_index'] - evt_0['tail_index']
        
        res['return_level_10_diff'] = evt_1['return_level_10'] - evt_0['return_level_10']
        res['return_level_50_diff'] = evt_1['return_level_50'] - evt_0['return_level_50']
        res['extreme_gap_ratio_diff'] = evt_1['extreme_gap_ratio'] - evt_0['extreme_gap_ratio']
        
        # ============================================================
        # NEW CATEGORY 23: Quantile Regression Slopes
        # ============================================================
        qreg_0 = get_quantile_regression_slopes(v0)
        qreg_1 = get_quantile_regression_slopes(v1)
        
        res['qreg_10_diff'] = qreg_1['qreg_10'] - qreg_0['qreg_10']
        res['qreg_25_diff'] = qreg_1['qreg_25'] - qreg_0['qreg_25']
        res['qreg_50_diff'] = qreg_1['qreg_50'] - qreg_0['qreg_50']
        res['qreg_75_diff'] = qreg_1['qreg_75'] - qreg_0['qreg_75']
        res['qreg_90_diff'] = qreg_1['qreg_90'] - qreg_0['qreg_90']
        
        # Quantile spread (asymmetric behavior)
        res['qreg_spread_0'] = qreg_0['qreg_90'] - qreg_0['qreg_10']
        res['qreg_spread_1'] = qreg_1['qreg_90'] - qreg_1['qreg_10']
        res['qreg_spread_diff'] = res['qreg_spread_1'] - res['qreg_spread_0']
        
        # ============================================================
        # NEW CATEGORY 24: Copula-Based Dependency Features
        # ============================================================
        copula_feats = get_copula_features(v0, v1)
        
        res['kendall_tau_diff'] = copula_feats['kendall_tau']
        res['spearman_rho_diff'] = copula_feats['spearman_rho']
        res['tail_dep_upper_diff'] = copula_feats['tail_dep_upper']
        res['tail_dep_lower_diff'] = copula_feats['tail_dep_lower']
        res['rank_corr_avg_diff'] = copula_feats['rank_corr_diff']

        # ============================================================
        # NEW CATEGORY 25: Wavelet Features (PyWavelets)
        # ============================================================
        # Using db4 (Daubechies 4) which is good for detecting breaks
        wav_0 = get_wavelet_features(v0, wavelet='db4')
        wav_1 = get_wavelet_features(v1, wavelet='db4')
        
        # Calculate differences for each wavelet feature
        for k in wav_0.keys():
            if k in wav_1:
                res[f'{k}_diff'] = wav_1[k] - wav_0[k]
                res[f'{k}_ratio'] = wav_1[k] / (wav_0[k] + 1e-9)
        
        return pd.Series(res)

    # Apply calculation
    distances = id_grouper.apply(calc_all_features)
    
    # Ensure distances is a DataFrame
    if isinstance(distances, pd.Series):
        distances = distances.to_frame()
        
    features = pd.concat([features, distances], axis=1)
    
    # Ensure all column names are strings to avoid sklearn/lightgbm errors
    features.columns = features.columns.astype(str)
    
    return features


def extract_features_with_contagion(df: pd.DataFrame, n_pc_components: int = 10) -> pd.DataFrame:
    """
    Extract features AND add cross-sectional PC contagion features.
    
    This is a two-stage process:
    1. Extract per-series features using extract_features()
    2. Compute cross-sectional PC contagion using get_pc_contagion_features()
    3. Join the results
    
    Args:
        df: Raw data DataFrame with 'id', 'period', 'value' columns
        n_pc_components: Number of principal components for contagion (default: 10)
        
    Returns:
        DataFrame with all features including PC contagion
    """
    # Step 1: Extract per-series features
    print("Extracting per-series features...")
    features = extract_features(df)
    
    # Step 2: Compute PC contagion features (cross-sectional)
    print(f"Computing PC contagion features ({n_pc_components} components)...")
    contagion_features = get_pc_contagion_features(features, n_components=n_pc_components)
    
    # Step 3: Join
    if not contagion_features.empty:
        features = features.join(contagion_features)
        print(f"Added {len(contagion_features.columns)} PC contagion features.")
    else:
        print("Warning: No contagion features computed (insufficient data).")
    
    return features
