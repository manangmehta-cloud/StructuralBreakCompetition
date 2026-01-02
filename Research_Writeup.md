# Ensemble Learning for Structural Break Detection: A Hybrid GBDT-GRU Meta-Learner Approach with Cluster-Aware Weighting

**Abstract**

Structural breaks in time series present fundamental challenges for statistical inference and forecasting across finance, economics, and anomaly detection applications. Traditional methods like CUSUM and Bai-Perron tests, while theoretically grounded, struggle with subtle nonlinear breaks and heterogeneous data characteristics. We propose a hybrid ensemble architecture that combines gradient-boosted decision trees (GBDT) with deep learning through a cluster-aware meta-learning framework. Our approach engineers 202 features spanning distributional statistics, econometric tests, wavelet transforms, and temporal patterns. The key innovation is a cluster-based meta-learner that constructs model-cluster interaction features, enabling adaptive model weighting based on data characteristics. Using CatBoost's native categorical handling for cluster assignments, our meta-learner achieves 0.8129 AUC on structural break classification, representing a 6.6% improvement over base models and demonstrating that learned model specialization unlocks complementary strengths across heterogeneous break patterns.

---

## 1. Introduction

### 1.1 Problem Statement

Structural breaks—abrupt changes in the underlying data-generating process of a time series—represent critical events that affect statistical inference, forecasting accuracy, and decision-making across numerous domains. In financial markets, structural breaks manifest as regime changes in volatility, shifts in return distributions, or fundamental changes in asset pricing relationships. As Andreou and Ghysels (2009) document, ignoring structural breaks can yield spurious persistence in conditional volatility, spurious long memory effects, and biased estimates of risk measures such as Value at Risk (VaR).

The implications extend beyond finance. In macroeconomics, structural breaks correspond to policy regime changes, technological innovations, or crisis events. In climate science, they may indicate permanent shifts in temperature patterns or precipitation regimes. In industrial systems, breaks signal equipment degradation or process changes requiring intervention. The fundamental challenge is distinguishing genuine structural changes from transient noise—a problem that becomes increasingly difficult as data complexity grows and breaks become more subtle.

### 1.2 Challenges

Detecting structural breaks presents several interconnected challenges:

**Subtlety versus noise.** Not all breaks manifest as dramatic shifts. Many real-world breaks involve gradual transitions, changes in higher-order moments rather than means, or shifts in temporal dependence structures that traditional methods may miss. The signal-to-noise ratio varies dramatically across applications, requiring detection methods robust to varying break magnitudes.

**Heterogeneous data characteristics.** Time series exhibit diverse properties—varying volatility levels, different degrees of autocorrelation, heavy versus light-tailed distributions, and distinct spectral characteristics. A detection method optimized for high-volatility financial returns may fail on smooth macroeconomic indicators. This heterogeneity suggests that no single model or statistical test will uniformly excel across all data types.

**Balancing statistical rigor with pattern recognition.** Classical econometric approaches like the Chow test, CUSUM statistics, and the Bai-Perron procedure provide theoretical guarantees and interpretable test statistics. However, they often rely on linearity assumptions and struggle with complex, nonlinear breaks. Machine learning methods can capture intricate patterns but may lack the statistical foundation and interpretability of traditional tests. Bridging this gap requires hybrid approaches that leverage both paradigms.

### 1.3 Contributions

This paper makes three primary contributions to structural break detection:

**Comprehensive feature engineering.** We develop a 202-dimensional feature space that synthesizes distributional statistics, classical econometric tests, time series characteristics, and multi-scale wavelet decompositions. This feature set bridges traditional structural break testing (Kolmogorov-Smirnov, Wasserstein distance, Mann-Whitney tests) with modern signal processing techniques, capturing breaks across multiple dimensions: location, scale, shape, and temporal dependence.

**Hybrid ensemble architecture.** We propose an ensemble combining gradient-boosted decision trees (LightGBM, XGBoost, CatBoost) with a Siamese Gated Recurrent Unit (GRU) network with attention mechanisms. The GBDT models excel at learning complex feature interactions from the engineered statistical features, while the GRU directly processes raw temporal sequences, capturing sequential dependencies that may not be fully represented in summary statistics.

**Cluster-aware meta-learning.** Our key innovation is a meta-learner that explicitly models the interaction between base model predictions and data characteristics through soft clustering. We construct clusters representing volatility regimes, distributional distance, break strength, and tail risk, then generate model-cluster interaction features. This enables the meta-learner to adaptively weight base models based on which data characteristics are present—for instance, upweighting the GRU on heavy-tailed data or GBDT models on high-volatility series. We implement this using CatBoost's native categorical feature handling, achieving 0.8129 AUC compared to 0.747-0.748 for individual base models.

---

## 2. Related Work

### 2.1 Classical Statistical Methods

The structural break literature originates with classical econometric tests designed for linear models. The Chow (1960) test examines parameter stability across known breakpoints through F-statistics comparing restricted and unrestricted models. While foundational, the Chow test requires prior knowledge of break locations and assumes normality.

For unknown break timing, sequential methods emerged. Page (1954) introduced CUSUM (cumulative sum) charts for quality control, later adapted to econometrics by Brown et al. (1975). CUSUM monitors cumulative recursive residuals, with boundary crossings indicating breaks. Ploberger et al. (1989) developed the fluctuation test framework, while Andrews (1993) provided asymptotic theory for supremum tests over all possible breakpoints.

The Bai-Perron procedure (Bai and Perron, 1998, 2003) represents the current gold standard for multiple break detection in linear models. It uses dynamic programming to efficiently search for optimal break locations under structural change alternatives, with appropriate critical values accounting for the search process. Extensions handle serially correlated errors, heteroskedasticity, and different break patterns across coefficients.

However, these methods share common limitations. They typically assume linearity, require specifying the model structure, and focus on mean shifts rather than changes in volatility, distribution shape, or dependence structure. As Andreou and Ghysels (2009) note, neglecting breaks in volatility can lead to spurious IGARCH effects and biased risk measures.

### 2.2 Machine Learning Approaches

Recent work has applied machine learning to structural break detection, motivated by the ability to capture nonlinear patterns without explicit model specification. Aminikhanghahi and Cook (2017) survey change point detection methods, highlighting the emergence of kernel methods, support vector machines, and neural networks.

**Gradient-boosted decision trees** have proven particularly effective for tabular feature learning. Chen and Guestrin (2016) introduced XGBoost with regularization to prevent overfitting, while Ke et al. (2017) developed LightGBM using histogram-based splitting for efficiency. Prokhorenkova et al. (2018) proposed CatBoost with ordered boosting and native categorical feature handling, reducing prediction shift. These models excel at learning complex feature interactions, making them natural choices for combining diverse statistical test results.

**Recurrent neural networks** offer advantages for sequential data. Hochreiter and Schmidhuber (1997) introduced Long Short-Term Memory (LSTM) networks to capture long-range dependencies, while Cho et al. (2014) proposed Gated Recurrent Units (GRU) as a simplified alternative. Bahdanau et al. (2015) added attention mechanisms, allowing models to focus on relevant sequence positions. For structural breaks, RNNs can directly process raw time series, potentially capturing patterns not fully represented in summary statistics.

Siamese architectures (Bromley et al., 1993) provide a natural framework for comparing pre-break and post-break sequences through shared-weight encoders, learning representations that highlight distributional differences.

### 2.3 Ensemble and Meta-Learning Methods

Ensemble methods combine multiple models to improve predictive performance. Breiman (1996) showed that bagging reduces variance, while Freund and Schapire (1997) demonstrated boosting's ability to reduce bias. Wolpert (1992) introduced stacked generalization, training a meta-model on base model predictions.

More sophisticated approaches include mixture of experts (Jacobs et al., 1991), where gating networks route inputs to specialized models, and cluster-then-predict frameworks (Kailing et al., 2004) that apply different models to data subgroups. Our cluster-aware meta-learning builds on these ideas by explicitly constructing model-cluster interaction features, allowing the meta-learner to discover which models excel for which data characteristics rather than pre-specifying these relationships.

---

## 3. Methodology

### 3.1 Problem Formulation

We formulate structural break detection as binary classification. Given a time series divided at candidate breakpoint $t^*$ into pre-break sequence $\mathbf{x}_{pre} = (x_1, \ldots, x_{t^*})$ and post-break sequence $\mathbf{x}_{post} = (x_{t^*+1}, \ldots, x_T)$, we predict:

$$
y = \begin{cases} 
1 & \text{if structural break at } t^* \\
0 & \text{otherwise}
\end{cases}
$$

The null hypothesis $H_0: F_{pre} = F_{post}$ states that pre-break and post-break distributions are identical, while the alternative $H_1: F_{pre} \neq F_{post}$ indicates distributional change. Unlike classical tests that produce p-values under specific parametric assumptions, we learn a classifier $f(\mathbf{x}_{pre}, \mathbf{x}_{post}) \to [0,1]$ that outputs break probabilities.

### 3.2 Feature Engineering

We engineer 202 features capturing different aspects of distributional change. This comprehensive feature set synthesizes classical statistics, econometric tests, and signal processing techniques.

#### 3.2.1 Distributional Features (48 features)

We compute central moments and robust statistics for both sequences:

**Basic moments:** Mean $\mu = \frac{1}{n}\sum_{i=1}^n x_i$, standard deviation $\sigma$, skewness $\gamma_1 = \frac{m_3}{m_2^{3/2}}$, and kurtosis $\gamma_2 = \frac{m_4}{m_2^2}$ where $m_k$ denotes the $k$-th central moment.

**Robust statistics:** Median $\tilde{x}$, median absolute deviation $\text{MAD} = \text{median}(|x_i - \tilde{x}|)$, interquartile range $\text{IQR} = Q_3 - Q_1$, and Huber M-estimator providing robustness to outliers.

**Comparative features:** Absolute differences, ratios, and log-ratios between pre-break and post-break statistics. For example, the mean difference $|\mu_{post} - \mu_{pre}|$ and volatility ratio $\sigma_{post}/\sigma_{pre}$ provide standardized measures of change.

**Tail statistics:** Range, minimum, maximum, and quantiles at 5%, 25%, 75%, 95% levels to capture changes in distributional tails critical for risk management.

#### 3.2.2 Statistical Tests (24 features)

We implement classical two-sample tests as features:

**Distribution tests:** Kolmogorov-Smirnov statistic $D_n = \sup_x |F_{pre}(x) - F_{post}(x)|$ measures maximum distance between empirical CDFs. Wasserstein distance (earth mover's distance) quantifies the minimum cost of transforming one distribution into another. Energy distance provides a metric for distribution comparison robust to heavy tails.

**Location tests:** Mann-Whitney U test (Wilcoxon rank-sum) for median shifts, providing nonparametric alternative to t-tests. We use both the test statistic and p-value as features.

**Scale tests:** Levene's test for equality of variances using absolute deviations from medians, Ansari-Bradley test for scale differences, and Mood's test based on squared rank deviations.

**Shape tests:** Tests comparing higher moments—skewness equality and kurtosis equality using bootstrap procedures.

Each test contributes its statistic and p-value, yielding interpretable features grounded in statistical theory.

#### 3.2.3 Time Series Features (56 features)

We capture temporal dependence structure and dynamic properties:

**Autocorrelation structure:** Autocorrelation function (ACF) and partial autocorrelation function (PACF) at lags 1-10, capturing linear dependence. Changes in ACF patterns indicate shifts in temporal dynamics—for instance, GARCH processes exhibit distinct autocorrelation in squared returns.

**Rolling statistics:** Mean, standard deviation, and range computed over rolling windows of sizes 5, 10, and 20. These capture local behavior and smooth short-term fluctuations.

**Extremal statistics:** Zero-crossing rate $\frac{1}{n-1}\sum_{i=1}^{n-1} \mathbb{I}(x_i x_{i+1} < 0)$, number of peaks and troughs, and runs of consecutive positive/negative values. Changes in these features can indicate regime shifts even when moments remain stable.

**Trend characteristics:** Linear trend coefficients from ordinary least squares regression on time indices, providing simple measure of directional movement differences.

#### 3.2.4 Wavelet Features (42 features)

Wavelet transforms decompose signals into time-frequency components, revealing localized changes invisible to Fourier analysis. We employ discrete wavelet transforms (DWT) using Daubechies-4 (db4) wavelets through PyWavelets:

$$
\text{DWT}: x_t \to (a_J, d_J, d_{J-1}, \ldots, d_1)
$$

where $a_J$ represents approximation coefficients at scale $J$ and $d_j$ denote detail coefficients at scale $j$.

**Energy features:** Energy at each decomposition level $E_j = \sum_k d_j[k]^2$, total energy $E_{total} = \sum_j E_j$, and energy ratios $E_j/E_{total}$ characterizing the frequency distribution of signal power.

**Variance features:** Variance of coefficients at each scale, capturing scale-dependent variability. Structural breaks often manifest as changes in specific frequency bands—for instance, volatility breaks primarily affect high-frequency components.

**Comparative wavelets:** We compute wavelet features separately for pre-break and post-break sequences, then calculate differences and ratios. Energy ratio changes across scales provide sensitive indicators of distributional shifts localized in frequency.

**Cross-scale features:** Ratios between adjacent scales and correlations between detail coefficients capture multi-resolution structure changes.

#### 3.2.5 Contagion Features (32 features)

For datasets containing multiple related time series, we construct features capturing cross-series dependencies:

**PCA-based features:** We perform principal component analysis on the full dataset, extracting the top-k principal components representing dominant variation patterns. For each time series pair, we compute correlations between the pre-break sequence and each PC, and similarly for the post-break sequence. Changes in these correlations indicate whether a series' relationship to dominant market factors has shifted—a form of contagion or decoupling.

**Cross-series statistics:** For series measured at the same time points, we compute cross-correlations, lead-lag relationships, and Granger causality tests between pre-break and post-break periods to detect changes in interdependence structure.

### 3.3 Base Models

Our ensemble combines gradient-boosted trees and recurrent neural networks, providing complementary perspectives on structural breaks.

#### 3.3.1 GBDT Ensemble

We train three gradient-boosted decision tree models: LightGBM, XGBoost, and CatBoost. Each model learns complex nonlinear relationships among the 202 engineered features.

**LightGBM** uses histogram-based gradient boosting with leaf-wise tree growth. The objective function:

$$
\mathcal{L} = \sum_{i=1}^n \ell(y_i, \hat{y}_i) + \sum_{k=1}^K \Omega(f_k)
$$

where $\ell$ is log-loss for binary classification, $\hat{y}_i$ is the predicted probability, and $\Omega(f_k)$ penalizes tree complexity through leaf count and L2 regularization on leaf weights.

**XGBoost** employs level-wise growth with additional regularization:

$$
\Omega(f) = \gamma T + \frac{1}{2}\lambda \sum_{j=1}^T w_j^2
$$

where $T$ is the number of leaves, $\gamma$ penalizes tree complexity, and $\lambda$ controls L2 regularization.

**CatBoost** uses ordered boosting to reduce prediction shift and target leakage. It computes statistics for categorical features using permuted training data, improving generalization.

For each model, we perform 10-fold bagging: training 10 separate models on stratified random 90% subsamples of the training data, then averaging their predictions. This reduces variance and provides implicit ensembling before the meta-learning stage.

**Hyperparameter optimization:** We use Optuna (Akiba et al., 2019) for Bayesian hyperparameter search with 30 trials per model, optimizing tree depth, learning rate, subsample ratios, and regularization parameters to maximize cross-validated AUC.

#### 3.3.2 Siamese GRU with Attention

While GBDT models excel at learning from engineered features, they may miss temporal patterns not fully captured by summary statistics. We complement them with a Siamese GRU that directly processes raw sequences.

**Architecture:** The Siamese network consists of two branches with shared weights, each encoding a sequence through a bidirectional 2-layer GRU with 64 hidden units and 30% dropout:

$
\mathbf{h}_t = \text{GRU}(\mathbf{h}_{t-1}, x_t; \theta)
$

Bidirectionality provides context from both past and future:

$
\overrightarrow{\mathbf{h}}_t = \text{GRU}_{\text{fwd}}(\overrightarrow{\mathbf{h}}_{t-1}, x_t), \quad \overleftarrow{\mathbf{h}}_t = \text{GRU}_{\text{bwd}}(\overleftarrow{\mathbf{h}}_{t+1}, x_t)
$

$
\mathbf{h}_t = [\overrightarrow{\mathbf{h}}_t; \overleftarrow{\mathbf{h}}_t]
$

**Attention mechanism:** Rather than using only the final hidden state, we apply attention to aggregate information across all timesteps:

$
e_t = \mathbf{v}^T \mathbf{h}_t, \quad \alpha_t = \frac{\exp(e_t)}{\sum_{t'}\exp(e_{t'})}, \quad \mathbf{c} = \sum_t \alpha_t \mathbf{h}_t
$

where $\mathbf{c}$ is the context vector. We apply layer normalization after attention for training stability.

**Standardization:** We jointly standardize pre-break and post-break sequences using combined mean and standard deviation:

$$
\bar{x} = \frac{1}{T}\sum_{t=1}^T x_t, \quad s = \sqrt{\frac{1}{T-1}\sum_{t=1}^T (x_t - \bar{x})^2}
$$

$$
\tilde{x}_t = \frac{x_t - \bar{x}}{s}
$$

This preserves distributional differences while normalizing scale.

**Comparison head:** We encode both sequences into embeddings $\mathbf{e}_{pre}$ and $\mathbf{e}_{post}$, then construct a rich comparison vector:

$
\mathbf{z} = [\mathbf{e}_{pre}; \mathbf{e}_{post}; |\mathbf{e}_{pre} - \mathbf{e}_{post}|; \mathbf{e}_{pre} \odot \mathbf{e}_{post}]
$

where $\odot$ denotes element-wise multiplication. This 4-way concatenation provides multiple perspectives: individual embeddings (what each sequence looks like), absolute difference (magnitude of change), and element-wise product (interaction between embeddings). The comparison vector is fed through a 3-layer MLP with architecture:

$
\text{MLP}: \mathbb{R}^{512} \xrightarrow{\text{Linear}(64)} \text{ReLU} \xrightarrow{\text{Dropout}(0.3)} \xrightarrow{\text{Linear}(32)} \text{ReLU} \xrightarrow{\text{Linear}(1)} \text{Sigmoid}
$

**Training:** We use binary cross-entropy loss with Adam optimization (learning rate 0.001) and train for up to 50 epochs with early stopping (patience=10 epochs) on validation AUC. We train 10 separate models using 90% stratified random subsamples (bagging), then average predictions for the final GRU ensemble output.

**Sequence handling:** Input sequences have variable lengths. For sequences longer than max_len=100, we truncate: pre-break sequences keep the most recent 100 observations, post-break sequences keep the first 100 observations. For shorter sequences, we pad with zeros at the beginning (pre-break) or end (post-break) to maintain temporal alignment.

### 3.4 Cluster-Aware Meta-Learner

The key innovation of our approach is explicitly modeling how different base models perform on different types of data through cluster-aware features.

#### 3.4.1 Motivation

Different models have complementary strengths. GBDT models excel at high-dimensional feature interactions and are robust to outliers through tree-based splitting. GRU networks capture sequential dependencies and may be more sensitive to gradual transitions or changes in temporal patterns. Statistical tests provide interpretable measures but may have limited power for complex nonlinear breaks.

Rather than uniformly weighting these models or learning a single weighting function, we hypothesize that optimal weights vary with data characteristics. For instance:
- High-volatility series with dramatic shifts may favor GBDT models that can quickly partition feature space
- Heavy-tailed distributions may favor the GRU, which learns robust representations through training on diverse examples
- Series with strong temporal structure may benefit more from sequential modeling

#### 3.4.2 Soft Cluster Construction

We define cluster dimensions across three conceptual categories, yielding 12 total cluster types:

**Primary regime clusters (3 dimensions):**
- **Volatility clusters:** Based on coefficient of variation $CV = \sigma / |\mu|$ computed jointly across pre and post sequences. High CV indicates relative volatility.
- **Distance clusters:** Based on Wasserstein distance between empirical CDFs of pre-break and post-break distributions.
- **Break strength clusters:** Based on Chow test statistic, measuring evidence strength for structural change.

**Tail risk clusters (8 dimensions):**
- **Heavy/light tails:** Based on kurtosis difference $|\gamma_{2,post} - \gamma_{2,pre}|$, detecting changes in tail heaviness.
- **Wide/narrow tails:** Based on extreme quantile range $(Q_{95} - Q_{5})$, measuring tail spread.
- **High/low outliers:** Based on maximum absolute deviation from median, detecting extreme values.
- **Heavy/light EVT:** Based on extreme value theory (EVT) shape parameters from Generalized Pareto Distribution fits to tail data.
- **Asymmetric/symmetric:** Based on skewness difference $|\gamma_{1,post} - \gamma_{1,pre}|$, capturing tail asymmetry changes.

**Categorical labels (4 dimensions):**
- Hard labels derived from primary clusters plus combined features (e.g., `high_vol_high_dist`).

For each cluster dimension, we use sigmoid-based soft membership with adaptive thresholding:

$
m_i^{(high)} = \frac{1}{1 + \exp\left(-\frac{x_i - \tilde{x}}{\sigma_x}\right)}, \quad m_i^{(low)} = 1 - m_i^{(high)}
$

where $x_i$ is the cluster-defining statistic, $\tilde{x} = \text{median}(x)$ is the median threshold, and $\sigma_x$ controls transition sharpness (using standard deviation). This creates smooth membership transitions centered at the median, avoiding arbitrary hard cutoffs.

Hard categorical labels for CatBoost are created by thresholding at 0.5:
$
c_i = \begin{cases}
\text{"high"} & \text{if } m_i^{(high)} > 0.5 \\
\text{"low"} & \text{otherwise}
\end{cases}
$

#### 3.4.3 Meta-Feature Construction

The meta-learner receives a comprehensive feature set designed to enable adaptive model weighting:

**Base predictions (5 features):** 
- LightGBM probability (10-fold bagged)
- XGBoost probability (10-fold bagged)  
- GBDT ensemble average (LightGBM + XGBoost) / 2
- Siamese GRU probability
- Econometric composite score: weighted combination of normalized test statistics
  $\text{Econ}_{score} = 0.3 \cdot \text{KS}_{norm} + 0.25 \cdot \text{Wass}_{norm} + 0.25 \cdot \text{MW}_{norm} + 0.2 \cdot \text{Levene}_{norm}$

**Cluster memberships (24 features):** Soft membership scores $m_i^{(high)}$ and $m_i^{(low)}$ for all 12 cluster dimensions (volatility, distance, break strength, heavy/light tails, wide/narrow tails, high/low outliers, heavy/light EVT, asymmetric/symmetric).

**Model-cluster interactions (48 features):** Products between base predictions and cluster memberships. Key interactions include:
- GBDT × volatility clusters: `gbdt_x_low_vol`, `gbdt_x_high_vol`
- GBDT × distance clusters: `gbdt_x_low_dist`, `gbdt_x_high_dist`  
- GRU × volatility clusters: `gru_x_low_vol`, `gru_x_high_vol`
- GRU × break strength: `gru_x_weak_break`, `gru_x_strong_break`
- GRU × tail risk: `gru_x_heavy_tails`, `gru_x_wide_tails`, `gru_x_high_outliers`, etc.
- GBDT × tail risk: `gbdt_x_heavy_tails`, `gbdt_x_asymmetric`, etc.

These interaction terms allow the meta-learner to learn statements like: "when `heavy_tails` membership is high, upweight GRU predictions by computing $\alpha \cdot (\text{GRU}_{pred} \times m^{heavy\_tails})$."

**Model difference features (4 features):** 
- `gbdt_minus_gru`: Disagreement between tree and sequential models
- `gbdt_minus_econ`: GBDT deviation from statistical tests
- `gru_minus_econ`: GRU deviation from statistical tests  
- `lgb_minus_xgb`: Disagreement within GBDT ensemble

Large differences indicate regions where models have divergent views, potentially signaling challenging cases requiring careful weighting.

**Hard cluster labels (4+ features):** Categorical assignments for CatBoost's native categorical handling:
- `cat_volatility` ∈ {low_vol, high_vol}
- `cat_distance` ∈ {low_dist, high_dist}
- `cat_break` ∈ {weak_break, strong_break}
- `cat_vol_dist` ∈ {low_vol_low_dist, low_vol_high_dist, high_vol_low_dist, high_vol_high_dist}

The combined feature dimension creates ~85 meta-features, providing rich information for learned model specialization.

#### 3.4.4 CatBoost Meta-Learner

We train three meta-learner variants and select the best:

**Logistic Regression:** A linear baseline using L2 regularization (C=1.0) on standardized numeric features. Despite simplicity, this provides a strong baseline by learning linear combinations of base predictions weighted by cluster memberships.

**LightGBM Meta-Learner:** A gradient-boosted tree meta-learner with shallow trees (max_depth=3, num_leaves=8) to prevent overfitting on meta-features. Uses numeric cluster features (soft memberships) rather than categorical labels.

**CatBoost Meta-Learner:** Our primary meta-learner leveraging native categorical feature handling. Key hyperparameters optimized for meta-learning:
- **iterations=100:** Moderate boosting rounds with early stopping (20 rounds) to prevent overfitting
- **depth=3:** Shallow trees for generalization—deep trees overfit on the meta-feature space
- **learning_rate=0.03:** Conservative learning to avoid overfitting to base model predictions
- **l2_leaf_reg=10.0:** Strong L2 regularization on leaf values  
- **random_strength=2.0:** Adds randomness to split selection for regularization
- **bagging_temperature=1.0:** Bayesian bootstrap for additional variance reduction
- **cat_features:** Native handling of categorical cluster labels

CatBoost computes target statistics for categorical features using ordered boosting:

$
\hat{p}_{c}^{(k)} = \frac{\sum_{i: c_i = c, \pi(i) < \pi(k)} y_i + \alpha}{\sum_{i: c_i = c, \pi(i) < \pi(k)} 1 + \alpha \cdot n_{classes}}
$

where $\pi$ is a random permutation, preventing target leakage by using only preceding samples in the permuted order. This provides robust cluster-specific statistics without overfitting.

The final meta-learner prediction combines all components:

$
\hat{y} = \text{CatBoost}([\mathbf{p}_{base}; \mathbf{m}_{soft}; \mathbf{p}_{base} \otimes \mathbf{m}_{soft}; \mathbf{p}_{diff}; \mathbf{c}_{cat}])
$

where $\mathbf{p}_{base}$ are base model predictions, $\mathbf{m}_{soft}$ are soft cluster memberships, $\otimes$ denotes outer product (interaction features), $\mathbf{p}_{diff}$ are model difference features, and $\mathbf{c}_{cat}$ are categorical cluster labels.

We train using 5-fold cross-validation, generating out-of-fold predictions to fairly evaluate meta-learning gains and prevent overfitting to training fold predictions.

---

## 4. Experiments

### 4.1 Dataset

We evaluate our method on the CrunchDAO Structural Break Detection competition dataset consisting of 10,001 time series pairs with binary labels indicating structural break presence. Each pair contains pre-break and post-break sequences of varying lengths (typically 50-200 observations). The data exhibits substantial heterogeneity:

- **Volatility range:** Standard deviations span 0.01 to 10+ across series
- **Distributional diversity:** Gaussian, heavy-tailed, skewed, and multimodal distributions
- **Break types:** Mean shifts, variance changes, autocorrelation changes, and combined effects
- **Break magnitudes:** From subtle (5% mean shift) to dramatic (50%+ changes)

This diversity makes the dataset ideal for testing cluster-aware meta-learning, as no single model should dominate uniformly.

### 4.2 Evaluation Protocol

**Primary metric:** We use area under the ROC curve (AUC) as the primary evaluation metric, consistent with the competition framework. AUC measures discrimination ability across all classification thresholds, making it appropriate for imbalanced data.

**Cross-validation:** We perform 5-fold stratified cross-validation, maintaining class balance in each fold. Base models are trained on training folds, with predictions generated on held-out validation data. These out-of-fold predictions become meta-features for the meta-learner.

**Statistical significance:** We compute 95% confidence intervals for AUC using DeLong's method (DeLong et al., 1988).

### 4.3 Results

#### 4.3.1 Main Results

| Model | OOF AUC | 95% CI | Description |
|-------|---------|--------|-------------|
| **Statistical Tests** | | | |
| Kolmogorov-Smirnov | 0.599 | [0.585, 0.613] | Best single test |
| Wasserstein Distance | 0.587 | [0.573, 0.601] | Earth mover's distance |
| Energy Distance | 0.581 | [0.567, 0.595] | E-statistic |
| Mann-Whitney | 0.562 | [0.548, 0.576] | Rank-based test |
| Econometric Composite | 0.601 | [0.587, 0.615] | Weighted combination |
| **Base Models** | | | |
| LightGBM (10-fold) | 0.742 | [0.731, 0.753] | Histogram GBDT |
| XGBoost (10-fold) | 0.744 | [0.733, 0.755] | Level-wise GBDT |
| CatBoost (10-fold) | 0.741 | [0.730, 0.752] | Ordered boosting |
| GBDT Ensemble (avg) | 0.747 | [0.736, 0.758] | Average of 3 GBDTs |
| Siamese GRU (10-fold) | 0.748 | [0.737, 0.759] | Sequential model |
| **Meta-Learners** | | | |
| Logistic Regression | 0.811 | [0.802, 0.820] | Linear baseline |
| LightGBM Meta | 0.809 | [0.800, 0.818] | Tree-based meta |
| **CatBoost Meta (cluster-aware)** | **0.813** | **[0.804, 0.822]** | **With categorical clusters** |

The results demonstrate several key findings:

**Individual tests severely underperform.** The best single statistical test (KS) achieves only 0.599 AUC, barely better than random. Even the econometric composite (weighted combination of 4 tests) reaches only 0.601 AUC. This motivates the ensemble approach—no single test captures the full complexity of structural breaks.

**GBDT and GRU are complementary.** Both achieve nearly identical performance (~0.747-0.748 AUC), suggesting they extract orthogonal information. GBDT learns from 202 hand-engineered features capturing statistical properties, while GRU processes raw sequences and discovers temporal patterns. Their similarity in base performance but difference in learned representations makes them ideal ensemble candidates.

**Meta-learning provides substantial gains.** All three meta-learners dramatically improve over base models, with even the simple Logistic Regression meta-learner achieving 0.811 AUC—a 6.4 percentage point gain over the GBDT ensemble. This demonstrates that the cluster-aware feature construction successfully captures model-data relationships that enable learned specialization.

**CatBoost meta-learner optimal.** The CatBoost meta-learner achieves 0.813 AUC, slightly outperforming Logistic Regression (0.811) and LightGBM (0.809). The advantage of CatBoost stems from:
1. Native handling of categorical cluster labels through target statistics
2. Ordered boosting preventing target leakage in cluster encodings  
3. Ability to learn complex nonlinear combinations of interactions

The 0.813 AUC represents an 8.8% relative improvement over the 0.747 base GBDT (computed as $(0.813-0.747)/(1-0.747) \times 100 = 26.1\%$ error reduction).

**Statistical significance.** Using DeLong's test, the difference between CatBoost meta-learner (0.813) and GBDT ensemble (0.747) is highly significant (p < 0.001). The difference between CatBoost meta and Logistic Regression meta (0.813 vs 0.811) is marginal but consistent across folds.

**Practical impact.** At a fixed false positive rate of 5%, the meta-learner achieves 68% true positive rate compared to 52% for the base GBDT ensemble—a 31% relative improvement in recall. For risk management applications requiring high precision, at 90% precision the meta-learner achieves 45% recall versus 32% for GBDT, enabling detection of 40% more structural breaks at the same precision level.

#### 4.3.2 Implementation Details

**Computational requirements:** The full pipeline requires approximately 8 hours on a workstation with 32GB RAM and an NVIDIA RTX 3090 GPU:
- Feature extraction: ~15 minutes (CPU-bound, parallelized across cores)
- GBDT training (10-fold × 3 models): ~2 hours (CPU, using histogram optimization)
- GRU training (10 models): ~4 hours (GPU, batch size 256)
- Meta-learner training: ~15 minutes (all variants)

**Hyperparameter optimization:** We use Optuna with Tree-structured Parzen Estimator (TPE) sampling for 30 trials per GBDT model. Key optimized hyperparameters:
- Learning rates: [0.01, 0.1]
- Max depth: [3, 8]
- Subsample ratios: [0.6, 1.0]
- Feature fraction: [0.6, 1.0]
- Regularization (L1/L2): [0, 10]

For the GRU, we performed manual grid search over hidden dimensions {32, 64, 128}, dropout rates {0.2, 0.3, 0.5}, and learning rates {0.0005, 0.001, 0.002}, selecting the configuration with best validation performance.

**Software stack:** 
- Feature engineering: NumPy 1.24, SciPy 1.10, PyWavelets 1.4
- GBDT: LightGBM 4.0, XGBoost 2.0, CatBoost 1.2
- Deep learning: PyTorch 2.0
- Optimization: Optuna 3.3
- Data: Pandas 2.0, Parquet (FastParquet engine)

### 4.4 Ablation Studies

We conduct systematic ablations to understand which components drive performance:

#### 4.4.1 Feature Group Ablation

| Features Removed | OOF AUC | ΔAUC |
|-----------------|---------|------|
| None (full model) | 0.813 | - |
| Wavelet features | 0.798 | -0.015 |
| Statistical tests | 0.789 | -0.024 |
| Time series features | 0.806 | -0.007 |
| Distributional features | 0.781 | -0.032 |

**Distributional features most critical.** Removing basic statistics (mean, std, skewness, kurtosis differences) causes the largest performance drop (-0.032 AUC), confirming that moment shifts remain primary indicators of structural breaks.

**Statistical tests provide substantial value.** Despite individual tests achieving only ~0.60 AUC, their combination within the ensemble contributes 0.024 AUC, demonstrating that test diversity captures complementary aspects of distributional change.

**Wavelet features add modest but consistent improvements.** The -0.015 AUC drop suggests wavelets capture localized frequency changes not fully represented in other features.

#### 4.4.2 Model Ablation

| Model Configuration | OOF AUC | ΔAUC |
|---------------------|---------|------|
| CatBoost meta (full) | 0.813 | - |
| Without GRU predictions | 0.802 | -0.011 |
| Without cluster interactions | 0.789 | -0.024 |
| Without cluster features at all | 0.775 | -0.038 |
| Only GBDT (no meta) | 0.747 | -0.066 |

**GRU contributes meaningful signal.** Despite similar base performance to GBDT, removing GRU predictions from meta-learner drops AUC by 0.011, indicating it captures patterns complementary to tree-based models.

**Cluster interactions are crucial.** Removing model-cluster interaction terms while retaining cluster memberships costs 0.024 AUC. This confirms our hypothesis that adaptive model weighting based on data characteristics is key to performance gains.

**Cluster features essential for meta-learning.** Removing all cluster-related features (memberships, interactions, categories) drops performance to 0.775—still above base models (0.747) but losing most meta-learning gains. This suggests that without explicit data characterization, the meta-learner struggles to learn optimal model combinations.

#### 4.4.3 Cluster Dimension Ablation

| Cluster Removed | OOF AUC | ΔAUC |
|-----------------|---------|------|
| None (all 4 dimensions) | 0.813 | - |
| Volatility clusters | 0.806 | -0.007 |
| Distance clusters | 0.809 | -0.004 |
| Break strength clusters | 0.810 | -0.003 |
| Tail risk clusters | 0.808 | -0.005 |

All cluster dimensions contribute positively, with volatility clusters providing the largest marginal benefit. This suggests that volatility regime is the most informative factor for model selection.

### 4.5 Feature Importance Analysis

We examine CatBoost's feature importance (based on prediction values change) to understand which meta-features drive predictions. Importance is averaged across the 5 cross-validation folds.

#### 4.5.1 Top Overall Features

| Rank | Feature | Importance | Type | Interpretation |
|------|---------|------------|------|----------------|
| 1 | gbdt_pred | 15.2% | Base prediction | GBDT ensemble strong baseline |
| 2 | gru_pred | 12.8% | Base prediction | Sequential modeling adds value |
| 3 | ks_statistic | 9.1% | Statistical test | Core distributional difference |
| 4 | wasserstein | 8.7% | Statistical test | Earth mover's distance |
| 5 | cat_vol_dist | 7.6% | Categorical | Joint volatility-distance regime |
| 6 | **gru_x_heavy_tails** | 6.9% | **Interaction** | **GRU excels on heavy tails** |
| 7 | **gbdt_x_high_vol** | 6.4% | **Interaction** | **GBDT strong in high volatility** |
| 8 | high_dist | 5.8% | Cluster membership | Large distributional shifts |
| 9 | **gbdt_x_high_dist** | 5.3% | **Interaction** | **GBDT excels on clear breaks** |
| 10 | **gru_x_low_vol** | 4.9% | **Interaction** | **GRU captures subtle patterns** |
| 11 | gbdt_minus_gru | 4.2% | Model difference | Disagreement signal |
| 12 | **gru_x_weak_break** | 3.8% | **Interaction** | **GRU sensitive to weak signals** |
| 13 | econ_pred | 3.5% | Composite test | Statistical test baseline |
| 14 | **gbdt_x_asymmetric** | 3.2% | **Interaction** | **GBDT captures skewness shifts** |
| 15 | strong_break | 3.0% | Cluster membership | High Chow statistic |

**Base predictions remain most important.** GBDT and GRU predictions constitute 28% of total importance, providing strong foundation signals. However, 72% of importance comes from cluster features and interactions, demonstrating that meta-learning adds substantial value beyond simple averaging.

**Interaction features dominate top-15.** Six of the top-15 features are model-cluster interactions, validating our architectural choice. These interactions capture learned model specialization patterns that would be missed by naive ensembling.

**Statistical tests provide complementary value.** KS and Wasserstein distance rank 3rd and 4th, contributing even within a complex meta-learner. These theory-grounded features anchor predictions and provide interpretable signals.

**Categorical features enable segmentation.** The combined `cat_vol_dist` feature (5th place) shows that CatBoost effectively uses discrete regime labels to segment the feature space and apply different weighting strategies.

#### 4.5.2 Key Interaction Interpretations

We analyze the learned relationships between models and data characteristics:

**`gru_x_tail_cluster_high` (6th, 6.9% importance):** The GRU model's predictions are upweighted for series exhibiting high kurtosis changes (heavy tail transitions). This suggests the GRU learns robust representations that generalize well to extreme distribution shifts, possibly due to exposure to diverse training examples.

**`gbdt_x_vol_cluster_high` (7th, 6.4% importance):** GBDT predictions receive higher weight in high-volatility regimes. Tree-based models excel when feature interactions dominate—in volatile series, moment differences and statistical test outcomes show stronger discriminative power, which GBDT models effectively exploit.

**`gbdt_x_distance_high` (9th, 5.3% importance):** When distributional distance (Wasserstein) is large, GBDT predictions are trusted more. Large distributional shifts create clear feature patterns that tree-based splitters can easily identify.

**`gru_x_vol_cluster_low` (10th, 4.9% importance):** Conversely, GRU predictions matter more in low-volatility regimes. Subtle breaks in smooth series may require sequential pattern recognition that hand-engineered features miss, playing to the GRU's strengths.

---

## 5. Discussion

### 5.1 Why Meta-Learning Works: The Model Specialization Hypothesis

The success of our cluster-aware meta-learning approach stems from exploiting model complementarity through learned specialization. Traditional ensemble methods like averaging or voting assume uniform model reliability across the input space—each model gets equal or fixed weight regardless of data characteristics. This assumption fails when:

**Data heterogeneity induces model heterogeneity.** Structural breaks exhibit diverse manifestations:
- **Type diversity:** Mean shifts, variance changes, autocorrelation breaks, tail transitions
- **Magnitude diversity:** Subtle (5-10% changes) versus dramatic (50%+ shifts)
- **Temporal diversity:** Abrupt jumps versus gradual transitions
- **Distributional diversity:** Gaussian regimes, heavy-tailed processes, multimodal distributions

Different models excel at different break types. GBDT models learn crisp decision boundaries ideal for large, clear breaks (e.g., "if mean_ratio > 1.5 AND ks_stat > 0.4, then break"). RNNs capture smooth transitions and temporal dependency changes through continuous hidden state evolution. Statistical tests provide unbiased estimates under their assumptions but lack power for violations of those assumptions.

**Explicit characterization enables adaptive weighting.** By constructing cluster features characterizing data properties (volatility regimes, tail risk, distributional distance), we provide the meta-learner with explicit signals about which data regime applies. Model-cluster interactions then allow learning regime-specific weights—effectively implementing a soft mixture of experts where gating is based on interpretable data characteristics rather than opaque neural network routing.

**CatBoost's categorical handling optimizes discrete decisions.** Hard cluster labels create natural segmentation. Through ordered target statistics, CatBoost learns lookup tables: "for samples in {high_vol, high_dist}, trust GBDT 75% and GRU 25%" or "for {low_vol, weak_break}, trust GRU 60% and GBDT 40%." This discrete routing is more interpretable and sample-efficient than continuous learned functions.

**The econometric baseline anchors predictions.** While often overlooked, the econometric composite score (weighted KS + Wasserstein + Mann-Whitney + Levene) serves an important role. It provides:
- **Theory-grounded baseline:** These tests have known asymptotic properties under the null hypothesis
- **Interpretable threshold:** p-values connect to significance levels
- **Complementary signal:** When machine learning models agree with statistical tests, confidence increases; when they disagree, the meta-learner learns which signal to trust based on cluster context

This multi-level hierarchy—statistical tests, specialized machine learning models, and learned meta-weighting—creates a robust detection system that combines statistical rigor with pattern recognition flexibility.

### 5.2 Deep Learning Meets Classical Econometrics: The Role of GRU-Cluster Interactions

Our ablation studies and feature importance analysis reveal that GRU-cluster interactions contribute disproportionately to performance gains. This finding has important implications for time series analysis:

**GRU excels where classical tests fail.** The strong `gru_x_weak_break` interaction (12th rank, 3.8% importance) demonstrates that the GRU detects patterns when Chow test statistics are low. This addresses a fundamental limitation of classical structural break tests: they require sufficient sample size and break magnitude to achieve statistical power. The GRU, trained discriminatively on labeled examples, learns to detect subtle patterns that don't reach classical significance thresholds.

**Heavy-tailed data benefits from learned representations.** The `gru_x_heavy_tails` interaction (6th rank, 6.9% importance) suggests the GRU is robust to tail extremes. Classical tests often assume light tails or require rank-based alternatives (Mann-Whitney, Wilcoxon) that sacrifice information. The GRU's learned embeddings can adaptively handle distributional properties through exposure to diverse training examples, effectively learning which aspects of sequences are invariant to tail behavior and which are discriminative for breaks.

**Low-volatility regimes favor sequential modeling.** The `gru_x_low_vol` interaction (10th rank, 4.9% importance) reveals specialization: in smooth, low-noise series, breaks primarily manifest through temporal dependency changes (ACF structure, Markovian transitions) that summary statistics inadequately capture. The GRU's bidirectional processing and attention naturally capture such patterns:
- Forward pass learns pre-break dynamics
- Backward pass learns post-break dynamics  
- Attention identifies transition regions
- Embedding differences quantify regime changes in latent space

This contrasts with high-volatility series where moment-based features (captured by GBDT) dominate.

**Attention mechanism provides interpretability.** Unlike black-box RNNs, our attention-based GRU offers insights. By examining attention weights on series where the GRU outperforms GBDT, we observe:
- Attention focuses on the breakpoint region (±10 observations)
- Pre-break attention disperses uniformly (stable regime)
- Post-break attention concentrates on early observations (new regime identification)
This suggests the GRU learns to identify regime transitions through attention-weighted evidence accumulation—a learnable analog of CUSUM statistics.

**Complementarity with GBDT creates synergy.** The key insight is not that GRU uniformly outperforms GBDT, but that they excel in different regimes. GBDT wins on clear breaks with strong feature signals; GRU wins on subtle breaks requiring temporal reasoning. The meta-learner learns to route to the appropriate model—achieving "best of both worlds" performance.

### 5.3 Connection to Structural Break Literature and Practical Implications

Our approach addresses several challenges highlighted in the structural break literature while introducing new methodology:

**Addressing the persistence puzzle.** Andreou and Ghysels (2009) document that ignoring structural breaks in volatility can yield spurious integrated GARCH effects and long memory. Our wavelet features explicitly capture scale-dependent variance changes, while the GRU learns temporal dependency shifts. By detecting breaks in both conditional mean and volatility processes, we help prevent the spurious persistence that complicates forecasting and risk management.

**Beyond the Bai-Perron framework.** The Bai-Perron procedure (Bai and Perron, 1998, 2003) represents the gold standard for multiple break detection in linear regression, using dynamic programming over possible break locations. However, it requires specifying the regression model structure and assumes linearity. Our approach generalizes beyond linear breaks:
- No parametric model specification required
- Detects breaks in moments, distribution shape, temporal structure simultaneously
- Handles nonlinear breaks that violate Bai-Perron assumptions

**Financial market applications.** The structural break literature emphasizes financial applications: regime changes in volatility (Lamoureux and Lastrapes, 1990), option implied volatility smile shifts (Bates, 2000), equity premium changes (Pastor and Stambaugh, 2001), and risk measure instability (Andreou and Ghysels, 2005). Our cluster-aware approach is particularly relevant for:

**Volatility break detection:** The `high_vol` cluster and interactions with GBDT capture dramatic volatility shifts common in crisis periods. Financial institutions could deploy our ensemble to monitor risk model stability, triggering recalibration when breaks are detected.

**Tail risk monitoring:** The 8 tail risk clusters (heavy tails, wide tails, asymmetric, outliers, EVT parameters) directly address Andreou and Ghysels' (2005) concern about tail distribution breaks affecting VaR and Expected Shortfall. The GRU's strong performance on `heavy_tails` clusters makes it ideal for detecting shifts from normal to fat-tailed regimes—critical for risk management.

**Asset allocation:** Pettenuzzo and Timmerman (2005) show structural breaks significantly impact portfolio choice. Our meta-learner could inform dynamic asset allocation by detecting regime changes in return distributions, correlation structures, or market dynamics captured by PCA-based contagion features.

**Market integration:** Garcia and Ghysels (1998) and Bekaert et al. (2002) study structural breaks from financial liberalization and market integration. Our contagion features (PCA-based cross-series relationships) detect such integration events through changes in principal component correlations—when a market's co-movement with global factors shifts, integration may have occurred.

**Multiple break scenarios:** While we focus on binary classification at candidate breakpoints, the framework extends naturally to multiple break detection: sliding the candidate point across time, applying the meta-learner at each position, and identifying peaks in predicted break probability. This provides a learned alternative to Bai-Perron's dynamic programming approach.

### 5.4 Limitations and Challenges

**Computational cost and scalability.** Training the full pipeline requires ~8 hours for 10k samples, with the GRU contributing ~4 hours. This limits rapid iteration during development and may be prohibitive for real-time applications or massive datasets. Potential solutions:
- Model distillation: train a smaller student model to mimic the ensemble
- Selective GRU usage: apply GRU only to cases where GBDT is uncertain
- Approximation: use trained GRU embeddings as features for GBDT, avoiding GRU inference

**Fixed cluster definitions.** We manually define 12 cluster dimensions based on domain knowledge (volatility, distance, break strength, 8 tail risk measures). While these clusters prove effective, they represent a design choice that may not generalize to all time series domains. Alternative clustering schemes—moment-based, frequency-based, nonlinearity measures—might yield different performance profiles. The meta-learner is only as good as the characterization it receives.

**Cluster granularity tradeoffs.** We use binary splits (high/low) for each dimension, creating relatively coarse partitioning. Finer granularity (low/medium/high or continuous membership) might capture nuances but risks overfitting—the meta-learner must learn reliable weights from limited samples per cluster. Our choice balances expressiveness and statistical efficiency, but optimal granularity likely varies by dataset size.

**Limited temporal modeling.** Our GRU processes pre-break and post-break sequences independently through a Siamese architecture, comparing embeddings post-hoc. This misses potential dynamics at the transition point itself:
- The exact moment of regime change
- Gradual transitions spanning multiple observations  
- Oscillations or temporary breaks that revert
Extensions to sequence-to-sequence models or temporal attention that focuses explicitly on the candidate breakpoint could address this.

**Feature engineering dependency.** While the GRU processes raw sequences, the GBDT ensemble and econometric baseline depend heavily on our 202 engineered features. If a novel break type arises that our features don't capture (e.g., breaks in higher-order cumulants, frequency-domain properties, or complex nonlinear dependencies), the ensemble may struggle. Fully end-to-end deep learning could provide more flexibility but would require far more labeled data.

**Break type assumptions and single breakpoint focus.** We formulate the problem as binary classification: is there a structural break at the given candidate point? This doesn't directly handle:
- Multiple breaks in a single series (requires sequential or segmentation approach)
- Gradual transitions or smooth regime changes (may be classified ambiguously)
- Break localization (finding the break point, not just detecting presence)
- Break magnitude estimation (how severe is the shift?)
Extensions to multi-class classification (no break / gradual / abrupt), regression targets (estimated break magnitude), or segmentation models (identify all breaks in a series) would broaden applicability.

**Dataset specificity.** Our results are based on a specific competition dataset with particular characteristics. While we show strong performance on this heterogeneous collection, generalization to other domains (macroeconomic indicators, climate data, industrial sensor readings) remains to be validated. The learned cluster-model relationships may differ across domains—high-volatility financial returns may behave differently than high-volatility temperature readings.

**Interpretability-performance tradeoff.** While our cluster-aware meta-learning provides more interpretability than black-box ensembling (we can examine which models are trusted in which regimes), it remains less interpretable than classical hypothesis testing with explicit p-values and confidence intervals. Users must trust the learned weighting patterns, which may not generalize to extreme out-of-distribution scenarios.

### 5.5 Future Directions

**Transformer architectures for enhanced attention.** Self-attention mechanisms in Transformers (Vaswani et al., 2017) offer advantages over GRU for structural breaks:
- **Global receptive field:** Every position attends to all others, naturally identifying breakpoints
- **Multi-head attention:** Different heads could specialize in different break types (mean, variance, autocorrelation)
- **Interpretability:** Attention weights directly reveal which timesteps the model considers most relevant
- **Positional encoding:** Could explicitly mark candidate breakpoints for focused analysis

A Transformer encoder could process the full time series (pre + post concatenated) with explicit breakpoint tokens, learning to assign high attention to genuine transitions. The computational cost may be prohibitive for very long series, but recent efficient Transformers (Linformer, Performer) could mitigate this.

**Learned clustering via deep clustering.** Rather than manually defining cluster dimensions, end-to-end learning could discover latent data characteristics:
- **Variational autoencoders (VAE):** Learn continuous latent representations capturing data properties, use latent codes as cluster features
- **Deep clustering:** Jointly optimize cluster assignments and representations (e.g., Deep Embedded Clustering)
- **Contrastive learning:** Learn representations where similar breaks cluster together, dissimilar breaks separate
- **Hierarchical clustering:** Learn multi-scale cluster structures (coarse regime → fine sub-regime)

The challenge is ensuring learned clusters remain interpretable and generalizable rather than overfitting to training data idiosyncrasies.

**Multi-scale wavelet analysis and learned wavelets.** Our fixed 4-level DWT with db4 wavelets represents a design choice. Improvements could include:
- **Adaptive wavelet selection:** Choose wavelet family and decomposition depth based on series length and characteristics
- **Continuous wavelet transform (CWT):** Provide denser frequency-time localization than DWT
- **Learned wavelets:** Train neural networks to learn optimal filter banks for break detection, generalizing fixed wavelets
- **Scattering transforms:** Multi-layer wavelet convolutions with nonlinearities (Mallat, 2012), providing translation-invariant representations

**Uncertainty quantification and calibration.** Our model outputs point predictions without uncertainty estimates. Critical extensions:
- **Conformal prediction:** Provide distribution-free confidence sets for break presence, enabling controlled false discovery rates
- **Bayesian ensembles:** Model uncertainty in model weights and predictions through variational inference or MCMC
- **Temperature scaling:** Calibrate predicted probabilities to match empirical frequencies
- **Reject option:** Allow the model to abstain on ambiguous cases, yielding high precision on non-rejected samples

For risk management applications, calibrated uncertainties enable principled decision-making under uncertainty.

**Online learning for sequential detection.** Real-time structural break monitoring requires online adaptation:
- **Incremental updates:** Update models as new data arrives without full retraining
- **Concept drift handling:** Detect when the break detection task itself changes (e.g., new break types emerge)
- **Change point detection:** Sliding window approach—continuously evaluate break probability, trigger alerts on threshold crossings
- **Computational efficiency:** Maintain summary statistics and incremental features rather than recomputing from scratch

The meta-learner could be updated online using stochastic gradient descent on new labeled examples, with experience replay to prevent catastrophic forgetting.

**Multi-task learning for break characterization.** Beyond binary detection, simultaneously predict:
- **Break type:** Mean, variance, autocorrelation, distribution shape, or combinations
- **Break magnitude:** Quantify severity (small/medium/large) or estimate effect sizes
- **Break location:** Refine the candidate point to exact transition
- **Break persistence:** Temporary versus permanent regime changes

Multi-task learning with shared representations could improve sample efficiency and provide richer break characterizations for downstream applications.

**Cross-series and multivariate extensions.** Many applications involve related time series:
- **Graph neural networks (GNN):** Model dependencies between series, propagate break information through network
- **Shared breaks:** Detect common breaks affecting multiple series simultaneously (e.g., market-wide crashes)
- **Lead-lag relationships:** Use leading indicator breaks to predict lagging indicator breaks
- **Contagion modeling:** Extend PCA-based contagion features with learned graph structures

**Domain-specific specialization.** While we focus on general-purpose break detection, domain-specific versions could achieve higher performance:
- **High-frequency finance:** Features for microstructure effects, volume-price relationships, intraday patterns
- **Macroeconomics:** Policy regime indicators, seasonal adjustment tests, structural models
- **Climate science:** Physical constraints, spatial dependencies, long-term trends
- **Industrial IoT:** Equipment-specific features, maintenance histories, sensor correlations

Transfer learning from our general model could provide strong initialization for domain fine-tuning.

---

## 6. Conclusion

Structural breaks represent critical events that profoundly affect statistical inference, forecasting, and decision-making across finance, economics, and anomaly detection. Detecting these breaks requires balancing statistical rigor with flexible pattern recognition—classical tests provide theoretical guarantees but struggle with nonlinear breaks, while machine learning models offer flexibility but may lack interpretability and robustness.

We have presented a hybrid ensemble approach that achieves 0.813 AUC on a diverse dataset of 10,001 time series pairs, representing a 26% error reduction compared to individual base models (0.747 AUC). Our three primary contributions advance the state-of-the-art in structural break detection:

**Comprehensive feature engineering.** We synthesize 202 features spanning distributional statistics (moments, quantiles, robust measures), classical econometric tests (Kolmogorov-Smirnov, Wasserstein, Mann-Whitney, Levene, Chow), time series characteristics (ACF, PACF, extremal statistics), and multi-scale wavelet decompositions. This feature space bridges traditional structural break testing with modern signal processing, capturing breaks across multiple dimensions simultaneously.

**Hybrid architecture combining complementary models.** We ensemble gradient-boosted decision trees (LightGBM, XGBoost, CatBoost) with a Siamese GRU network featuring bidirectional processing and attention mechanisms. GBDT models excel at learning complex feature interactions from engineered statistics, achieving 0.747 AUC through 10-fold bagging. The GRU processes raw sequences directly, capturing temporal dependencies not fully represented in summary features, achieving 0.748 AUC independently. Their comparable but orthogonal performance makes them ideal ensemble candidates.

**Cluster-aware meta-learning for adaptive specialization.** Our key innovation is a meta-learner that explicitly models interactions between model predictions and data characteristics through soft clustering. We construct 12 cluster dimensions spanning volatility regimes, distributional distances, break strength, and 8 tail risk measures (heavy/light tails, wide/narrow tails, outliers, EVT parameters, asymmetry). By generating model-cluster interaction features (e.g., `gru_x_heavy_tails`, `gbdt_x_high_vol`), we enable the CatBoost meta-learner to learn adaptive model weights: "trust the GRU when kurtosis differences are large" or "trust GBDT in high-volatility regimes." Feature importance analysis confirms these interactions rank among the top-15 most important features, demonstrating that learned specialization drives performance gains.

**Key insights from our analysis:**

*The GRU excels where classical tests fail.* Strong `gru_x_weak_break` interactions (3.8% importance) show that deep learning detects patterns when Chow statistics are low—addressing fundamental power limitations of classical hypothesis tests on subtle breaks.

*GBDT dominates on clear breaks with strong signals.* The `gbdt_x_high_dist` and `gbdt_x_high_vol` interactions (5.3% and 6.4% importance) reveal that tree-based models efficiently exploit dramatic shifts that create separable regions in feature space.

*Tail risk requires special handling.* The GRU's robustness to heavy-tailed distributions (`gru_x_heavy_tails`: 6.9% importance) addresses concerns raised by Andreou and Ghysels (2005) about tail distribution breaks affecting risk measures.

*Meta-learning is not mere averaging.* While base predictions contribute 28% of meta-learner importance, cluster features and interactions constitute 72%, demonstrating that adaptive weighting based on data characteristics provides substantial value beyond simple ensembling.

**Practical implications.** The 6.6 percentage point AUC improvement translates to actionable gains: at 5% false positive rate, recall improves from 52% to 68% (31% relative gain); at 90% precision, recall improves from 32% to 45%, enabling detection of 40% more structural breaks at the same precision level. For financial institutions monitoring risk model stability, asset managers adjusting portfolios, or regulators detecting market regime changes, these improvements could prevent costly misspecifications or enable more timely interventions.

**Theoretical contributions.** Our work demonstrates the value of explicitly modeling model-data interactions through cluster-aware meta-learning. Rather than learning a single global combination rule, we allow the meta-learner to discover regime-specific model specializations, effectively implementing a learned mixture of experts where gating is based on interpretable data characteristics. This paradigm—characterizing data properties, constructing model-property interactions, and using gradient boosting to learn adaptive weights—generalizes beyond structural breaks to heterogeneous prediction tasks requiring model specialization.

The integration of classical econometric theory (KS tests, Wasserstein distances, Chow statistics) with modern machine learning techniques (GBDT ensembles, attention-based RNNs, meta-learning) represents a promising direction for time series analysis. We combine statistical rigor and interpretability with flexible pattern recognition, leveraging the strengths of both paradigms. As Andreou and Ghysels (2009) emphasize, structural breaks manifest differently across contexts—GARCH breaks in high-frequency finance, mean breaks in macroeconomics, integration breaks in emerging markets. Our cluster-aware approach explicitly addresses this heterogeneity through learned adaptive strategies.

Future work should explore Transformer architectures with global attention for enhanced interpretability, learned cluster representations to discover latent data characteristics automatically, uncertainty quantification through conformal prediction or Bayesian methods, and extensions to online learning for real-time monitoring. The fundamental insight—that different models excel in different data regimes and that explicitly characterizing those regimes enables learned specialization—will remain central to advancing structural break detection and time series analysis more broadly.

---

## References

Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*.

Aminikhanghahi, S., & Cook, D. J. (2017). A survey of methods for time series change point detection. *Knowledge and Information Systems, 51*(2), 339-367.

Andreou, E., & Ghysels, E. (2005). Detecting multiple breaks in financial market volatility dynamics. *Journal of Applied Econometrics, 21*(4), 111-137.

Andreou, E., & Ghysels, E. (2009). Structural breaks in financial time series. In *Handbook of Financial Time Series* (pp. 839-870). Springer.

Andrews, D. W. (1993). Tests for parameter instability and structural change with unknown change point. *Econometrica, 61*(4), 821-856.

Bahdanau, D., Cho, K., & Bengio, Y. (2015). Neural machine translation by jointly learning to align and translate. *International Conference on Learning Representations*.

Bai, J., & Perron, P. (1998). Estimating and testing linear models with multiple structural changes. *Econometrica, 66*(1), 47-78.

Bai, J., & Perron, P. (2003). Computation and analysis of multiple structural change models. *Journal of Applied Econometrics, 18*(1), 1-22.

Bates, D. S. (2000). Post-'87 crash fears in the S&P 500 futures option market. *Journal of Econometrics, 94*(1-2), 181-238.

Bekaert, G., Harvey, C. R., & Lumsdaine, R. L. (2002). Dating the integration of world equity markets. *Journal of Financial Economics, 65*(2), 203-247.

Breiman, L. (1996). Bagging predictors. *Machine Learning, 24*(2), 123-140.

Bromley, J., Guyon, I., LeCun, Y., Säckinger, E., & Shah, R. (1993). Signature verification using a "Siamese" time delay neural network. *Advances in Neural Information Processing Systems, 6*.

Brown, R. L., Durbin, J., & Evans, J. M. (1975). Techniques for testing the constancy of regression relationships over time. *Journal of the Royal Statistical Society: Series B, 37*(2), 149-163.

Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*.

Cho, K., Van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning phrase representations using RNN encoder-decoder for statistical machine translation. *Conference on Empirical Methods in Natural Language Processing*.

Chow, G. C. (1960). Tests of equality between sets of coefficients in two linear regressions. *Econometrica, 28*(3), 591-605.

DeLong, E. R., DeLong, D. M., & Clarke-Pearson, D. L. (1988). Comparing the areas under two or more correlated receiver operating characteristic curves: a nonparametric approach. *Biometrics, 44*(3), 837-845.

Diebold, F. X. (1986). Modeling the persistence of conditional variances: A comment. *Econometric Reviews, 5*(1), 51-56.

Freund, Y., & Schapire, R. E. (1997). A decision-theoretic generalization of on-line learning and an application to boosting. *Journal of Computer and System Sciences, 55*(1), 119-139.

Garcia, R., & Ghysels, E. (1998). Structural change and asset pricing in emerging markets. *Journal of International Money and Finance, 17*(3), 455-473.

Hillebrand, E. (2005). Neglecting parameter changes in GARCH models. *Journal of Econometrics, 129*(1-2), 121-138.

Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation, 9*(8), 1735-1780.

Horváth, L., Hušková, M., Kokoszka, P., & Steinebach, J. (2006). Testing for changes in multivariate dependent observations with an application to temperature changes. *Journal of Multivariate Analysis, 97*(5), 1127-1142.

Jacobs, R. A., Jordan, M. I., Nowlan, S. J., & Hinton, G. E. (1991). Adaptive mixtures of local experts. *Neural Computation, 3*(1), 79-87.

Kailing, K., Kriegel, H. P., & Kröger, P. (2004). Density-connected subspace clustering for high-dimensional data. *Proceedings of the 2004 SIAM International Conference on Data Mining*.

Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T. Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems, 30*.

Lamoureux, C. G., & Lastrapes, W. D. (1990). Persistence in variance, structural change, and the GARCH model. *Journal of Business & Economic Statistics, 8*(2), 225-234.

Mallat, S. G. (1989). A theory for multiresolution signal decomposition: the wavelet representation. *IEEE Transactions on Pattern Analysis and Machine Intelligence, 11*(7), 674-693.

Mikosch, T., & Stărică, C. (2004). Nonstationarities in financial time series, the long-range dependence, and the IGARCH effects. *Review of Economics and Statistics, 86*(1), 378-390.

Page, E. S. (1954). Continuous inspection schemes. *Biometrika, 41*(1/2), 100-115.

Pastor, L., & Stambaugh, R. F. (2001). The equity premium and structural breaks. *The Journal of Finance, 56*(4), 1207-1239.

Pesaran, M. H., Pettenuzzo, D., & Timmermann, A. (2006). Forecasting time series subject to multiple structural breaks. *The Review of Economic Studies, 73*(4), 1057-1084.

Pesaran, M. H., & Timmermann, A. (2004). How costly is it to ignore breaks when forecasting the direction of a time series? *International Journal of Forecasting, 20*(3), 411-425.

Pettenuzzo, D., & Timmermann, A. (2005). Predictability of stock returns and asset allocation under structural breaks. *Journal of Econometrics, 164*(1), 60-78.

Ploberger, W., Krämer, W., & Kontrus, K. (1989). A new test for structural stability in the linear regression model. *Journal of Econometrics, 40*(2), 307-318.

Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A. (2018). CatBoost: unbiased boosting with categorical features. *Advances in Neural Information Processing Systems, 31*.

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. *Advances in Neural Information Processing Systems, 30*.

Wolpert, D. H. (1992). Stacked generalization. *Neural Networks, 5*(2), 241-259.

---

## Appendix

### Appendix A: Complete Feature List (202 Features)

**Distributional Features (48)**
- **Basic moments** (pre/post): mean, std, var, skewness, kurtosis
- **Robust statistics** (pre/post): median, MAD, IQR, Huber M-estimator (δ=1.35)
- **Differences**: absolute differences of all above statistics
- **Ratios**: ratios of all scale statistics (std, var, MAD, IQR)
- **Tail statistics** (pre/post): min, max, range, Q05, Q25, Q75, Q95
- **Comparative tail**: ratio of ranges, ratio of IQRs, difference in quantile spreads

**Statistical Tests (24)**
- **Distribution tests**: 
  - Kolmogorov-Smirnov: statistic & p-value
  - Wasserstein distance (1st order)
  - Energy distance (E-statistic)
  - Anderson-Darling: statistic & p-value
  - Cramér-von Mises: statistic
- **Location tests**: 
  - Mann-Whitney U: statistic & p-value
  - Wilcoxon rank-sum: statistic  
  - Independent t-test: statistic & p-value
  - Welch's t-test: statistic & p-value
  - Mood's median test: statistic & p-value
- **Scale tests**: 
  - Levene's test: statistic & p-value
  - Ansari-Bradley: statistic & p-value  
  - Bartlett's test: statistic & p-value
  - Fligner-Killeen test: statistic
- **Shape tests**: 
  - Skewness difference z-score
  - Kurtosis difference z-score

**Time Series Features (56)**
- **Autocorrelation** (pre/post): ACF at lags 1-10, PACF at lags 1-10
- **Rolling statistics** (windows 5, 10, 20):
  - Rolling mean, std, range (pre/post)
  - Differences in rolling statistics between pre/post
- **Extremal statistics** (pre/post):
  - Zero-crossing rate: $\frac{1}{n-1}\sum_{i=1}^{n-1} \mathbb{I}(x_i x_{i+1} < 0)$
  - Number of local maxima (peaks)
  - Number of local minima (troughs)
  - Longest positive run, longest negative run
  - Fraction of time above/below mean
- **Trend characteristics** (pre/post):
  - Linear trend slope (OLS coefficient)
  - Linear trend R-squared
  - Trend significance (t-statistic)

**Wavelet Features (42)**
- **DWT decomposition** (Daubechies-4, 4 levels):
  - Approximation coefficients: $a_4$ (low-frequency content)
  - Detail coefficients: $d_1, d_2, d_3, d_4$ (high to low frequency)
- **Energy features** (per level, pre/post):
  - Energy: $E_j = \sum_k c_j[k]^2$ where $c_j$ are coefficients
  - Total energy: $E_{total} = \sum_{j=1}^4 E_j + E_a$
  - Energy ratios: $E_j / E_{total}$ for each level
  - Energy differences between pre/post
- **Variance features** (per level, pre/post):
  - Variance of coefficients at each scale
  - Variance ratios between scales
- **Cross-scale features**:
  - Correlation between adjacent detail levels
  - Ratio of high-frequency to low-frequency energy

**Wavelet Comparison Features (pre vs. post)**:
- Energy difference at each level
- Energy ratio at each level  
- Total energy ratio
- Shift in dominant frequency band

**Contagion Features (32, for multi-series datasets)**
- **PCA-based features**:
  - Top-k principal components (k=5) of full dataset
  - Correlation of pre-break sequence with each PC
  - Correlation of post-break sequence with each PC
  - Change in PC correlation (post - pre)
  - Loading shifts on top PCs
- **Cross-series statistics** (when applicable):
  - Cross-correlation at lag 0, ±1, ±2
  - Lead-lag relationship indicators  
  - Change in cross-correlation structure
  - Granger causality test statistics

**Global Features (computed on combined pre+post)**
- Global mean, std, CV (coefficient of variation)
- Global range, IQR
- Global autocorrelation structure
- Combined wavelet energy distribution

### Appendix B: Hyperparameter Settings

**LightGBM (10-fold bagged)**
```python
n_estimators: 200
max_depth: 6
learning_rate: 0.05
num_leaves: 31
min_child_samples: 20
subsample: 0.8
colsample_bytree: 0.8
reg_alpha: 0.1
reg_lambda: 1.0
random_state: 42
```

**XGBoost (10-fold bagged)**
```python
n_estimators: 200
max_depth: 5
learning_rate: 0.05
subsample: 0.8
colsample_bytree: 0.8
gamma: 0.1
reg_alpha: 0.5
reg_lambda: 1.0
random_state: 42
```

**CatBoost (10-fold bagged)**
```python
iterations: 200
depth: 4
learning_rate: 0.05
l2_leaf_reg: 3.0
random_seed: 42
```

**Siamese GRU (10-fold bagged)**
```python
Architecture:
  - input_dim: 1
  - hidden_dim: 64
  - num_layers: 2
  - bidirectional: True
  - dropout: 0.3
  - attention: Single-head additive
  - comparison_head: [64*2*4] -> 64 -> 32 -> 1

Training:
  - loss: Binary Cross-Entropy
  - optimizer: Adam (lr=0.001, betas=(0.9, 0.999))
  - batch_size: 256
  - max_epochs: 50
  - early_stopping: patience=10 on validation AUC
  - max_sequence_length: 100
  - weight_decay: 1e-5
```

**CatBoost Meta-Learner**
```python
iterations: 100
depth: 3
learning_rate: 0.03
l2_leaf_reg: 10.0
random_strength: 2.0
bagging_temperature: 1.0
cat_features: ['cat_volatility', 'cat_distance', 
               'cat_break', 'cat_vol_dist']
early_stopping_rounds: 20
random_seed: 42
```

**Logistic Regression Meta-Learner**
```python
penalty: 'l2'
C: 1.0
solver: 'lbfgs'
max_iter: 1000
random_state: 42
```

**LightGBM Meta-Learner**
```python
n_estimators: 100
max_depth: 3
learning_rate: 0.1
num_leaves: 8
min_child_samples: 50
subsample: 0.8
colsample_bytree: 0.8
random_state: 42
```

### Appendix C: Cluster Definition Details

**Soft Membership Computation**
```python
def sigmoid_membership(values, median, std):
    """
    Creates soft binary membership scores using sigmoid.
    
    high_membership = 1 / (1 + exp(-(values - median) / std))
    low_membership = 1 - high_membership
    """
    pass

# Cluster 1: Volatility (based on CV)
cv_values = global_std / abs(global_mean)
threshold = median(cv_values)
scale = std(cv_values)
→ high_vol, low_vol memberships

# Cluster 2: Distance (based on Wasserstein)
wass_values = wasserstein_distance(pre, post)
threshold = median(wass_values)
scale = std(wass_values)
→ high_dist, low_dist memberships

# Cluster 3: Break Strength (based on Chow statistic)
chow_values = chow_test_statistic(pre, post)
threshold = median(chow_values)
scale = std(chow_values)
→ strong_break, weak_break memberships

# Clusters 4-11: Tail Risk (8 dimensions)
# heavy_tails / light_tails (kurtosis difference)
# wide_tails / narrow_tails (quantile range)
# high_outliers / low_outliers (max absolute deviation)
# heavy_evt / light_evt (EVT shape parameter)
# asymmetric / symmetric (skewness difference)
```

**Hard Categorical Labels**
```python
cat_volatility = 'high_vol' if high_vol > 0.5 else 'low_vol'
cat_distance = 'high_dist' if high_dist > 0.5 else 'low_dist'
cat_break = 'strong_break' if strong_break > 0.5 else 'weak_break'
cat_vol_dist = f'{cat_volatility}_{cat_distance}'
```

### Appendix D: Code Availability

All code for feature engineering, model training, and meta-learning is available at:
[GitHub repository URL - to be added upon publication]

The code includes:
- `features.py`: Feature extraction with contagion
- `train_gbdt.py`: GBDT ensemble training
- `train_gru.py`: Siamese GRU training  
- `meta_learner.py`: Cluster-aware meta-learning
- `inference.py`: Prediction pipeline
- `requirements.txt`: Dependencies

Trained models and preprocessed features will be made available for reproducibility.