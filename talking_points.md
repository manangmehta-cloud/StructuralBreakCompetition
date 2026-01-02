# Structural Break Detection Strategy: Talking Points

## Framework: Subject - Need - Benefit

### 1. Robust Statistics & Distributional Metrics
*   **Subject**: Implementation of Median Absolute Deviation (MAD), Huber M-estimators, and Wasserstein Distance instead of standard t-tests or variance ratios.
*   **Need**: Financial time series are famously heavy-tailed and prone to outliers. Standard metrics like mean and variance are extremely sensitive to these anomalies, leading to high False Positive rates (signaling a "break" just because of one extreme return).
*   **Benefit**: reduced noise and significantly improved signal stability. By measuring "earth mover's distance" (Wasserstein) and robust dispersion (MAD), the model detects genuine regime shifts in the *distribution* rather than just reacting to volatility spikes.

### 2. Cluster-Conditional Contagion (New!)
*   **Subject**: Dynamic "Contagion" features derived from Principal Component Analysis (PCA), specifically conditioned on "Financial-like" clusters.
*   **Need**: Structural breaks in finance are rarely isolated; they are often systemic (e.g., 2008, Covid). Standard univariate models treat every series as an island, missing the massive signal embedded in market-wide or sector-wide stress.
*   **Benefit**: Unlocked hidden predictive power. We discovered that **PC4 loading** (an idiosyncratic risk factor) was the #1 most predictive feature, but *only* when conditioned on the specific cluster of high-kurtosis assets. This "interaction feature" drove a major performance boost.

### 3. Siamese GRU with Attention
*   **Subject**: A custom Deep Learning architecture that processes two time windows (pre and post) as parallel "Siamese" twins, comparing their latent embeddings.
*   **Need**: Gradient Boosted Trees (XGBoost/LightGBM) are powerful but struggle with sequential dependencies and raw time-series patterns. They view data as a "bag of features" and miss the temporal evolution of a break.
*   **Benefit**: Captures the "shape" of the change. The Attention mechanism automatically learns to focus on the specific time-steps where the regime shifted, allowing the model to distinguish between a gradual drift and a snap structural break.

### 4. Hybrid Ensemble & Stacking
*   **Subject**: A meta-model that learns optimal weights for combining LightGBM, XGBoost, CatBoost, Siamese GRU, and classical Econometric tests.
*   **Need**: "No Free Lunch" theorem. Econometric tests (Chow, KS) have low power but high reliability. ML models have high power but can overfit. Relying on one approach leaves money on the table.
*   **Benefit**: State-of-the-art performance (**0.7466 AUC**). The ensemble automatically shifts weight: relying on the GRU for complex non-linear patterns and falling back to robust statistical tests when data is noisy, providing a superior risk-adjusted signal.
