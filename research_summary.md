# Structural Break Detection: Research Summary

## ADIA Lab Structural Break Open Benchmark Challenge

**Author:** Quantitative Research Team  
**Date:** December 2024  
**Final Ensemble CV AUC:** 0.6922

---

## 1. Problem Statement

### 1.1 Challenge Overview
The ADIA Lab Structural Break Challenge tasks participants with detecting structural breaks in univariate time series data. A structural break occurs when the underlying data-generating process changes abruptly at a specific point in time.

### 1.2 Data Characteristics
| Property | Value |
|----------|-------|
| Series Count | ~10,000 training series |
| Series Length | 1,000 - 5,000 data points |
| Label | Binary (0 = no break, 1 = structural break) |
| Boundary | Pre-defined split between Period 0 and Period 1 |

### 1.3 Evaluation Metric
**ROC AUC (Area Under the Receiver Operating Characteristic Curve)**

---

## 2. Research Questions

1. **Can machine learning outperform classical statistical tests for structural break detection?**
2. **What features best capture distributional changes across a boundary?**
3. **How can we handle heavy-tailed financial-style data effectively?**
4. **Does ensemble diversity improve robustness compared to single models?**

---

## 3. Domain Analysis

### 3.1 Data Characteristics Discovery
Through exploratory analysis, we identified key properties of the data:

| Metric | Value | Interpretation |
|--------|-------|----------------|
| **Average Kurtosis** | 17.4 | Extreme heavy tails (normal = 3) |
| **Average Autocorrelation** | 0.01 | Low, efficient-market-like behavior |
| **Stationary Percentage** | 99.99% | Nearly all series pass ADF test |
| **Domain Classification** | Financial/Economic | Consistent with synthetic financial data |

### 3.2 Implications for Modeling
- Heavy tails → Standard mean/variance statistics unreliable
- Low autocorrelation → Independent observations assumption reasonable
- Stationary data → Classical tests (CUSUM, KS) applicable

---

## 4. Experiment Setup

### 4.1 Data Pipeline
```
Raw Time Series → Split by Period → Feature Extraction → Preprocessing → Model Training
```

### 4.2 Validation Strategy
- **5-Fold Stratified Cross-Validation** for robust performance estimation
- **Out-of-Fold (OOF) predictions** for stacking and weight learning
- **Train/Test split (80/20)** for final evaluation

### 4.3 Feature Engineering
| Category | Features | Count |
|----------|----------|-------|
| Basic Moments | mean, var, skew, kurtosis (diff, ratio, abs_diff) | 12 |
| Distributional | Wasserstein, KS, Energy Distance | 3 |
| Power Features | Spectral Entropy, Hurst Exponent, CUSUM | 9 |
| Econometric Tests | Mann-Whitney, Levene, Ansari-Bradley, Mood | 4 |
| **Robust Statistics** | MAD, Huber M-estimator | 8 |
| **Total** | | **36+** |

---

## 5. Model Configurations

### 5.1 XGBoost Classifier
```python
XGBClassifier(
    n_estimators=500,
    max_depth=3,
    learning_rate=0.05,
    subsample=0.6,
    colsample_bytree=0.6,
    reg_lambda=1.0,      # L2 regularization
    reg_alpha=0.1,       # L1 regularization
    min_child_weight=5,
    eval_metric='auc',
    early_stopping_rounds=50
)
```
**Enhancement:** Wrapped with `CalibratedClassifierCV(method='sigmoid')` for Platt Scaling probability calibration.

### 5.2 Siamese GRU Network
```
Architecture:
├── Bidirectional GRU (2 layers, hidden=64)
├── Attention Mechanism
├── LayerNormalization
├── Rich Comparison Head:
│   └── [emb0, emb1, |emb0-emb1|, emb0*emb1]
├── Fully Connected (64 → 32 → 1)
└── Sigmoid Output
```

| Parameter | Value |
|-----------|-------|
| Dropout | 0.3 |
| Max Sequence Length | 100 |
| Input Normalization | Joint Z-score (per-series) |
| Epochs | 25 |
| Optimizer | Adam (lr=0.001) |

### 5.3 Econometric Tests
All tests computed as `1 - p_value` to produce [0, 1] scores:
- Kolmogorov-Smirnov (distribution-free)
- Mann-Whitney U (rank-based)
- Levene's Test (variance equality)
- Ansari-Bradley (dispersion)
- Mood's Median Test

---

## 6. Design Choices & Rationale

### 6.1 Removed: T-Test
**Reason:** T-test assumes normality. With kurtosis = 17.4 (extreme fat tails), t-test is unreliable. The meta-learner confirmed this by assigning only 0.58% weight.

### 6.2 Added: MAD (Median Absolute Deviation)
**Reason:** Robust measure of volatility with 50% breakdown point (half the data can be outliers without affecting the estimate).

### 6.3 Added: Huber M-Estimator
**Reason:** Robust location estimator that blends mean (for normal data) and median (for outliers). Parameter δ=1.345 gives 95% efficiency on normal data.

### 6.4 Platt Scaling Calibration
**Reason:** Boundary analysis showed 12.2% of predictions near 0.5 (uncertain). Calibration improved XGBoost AUC from 0.6615 → 0.6725 (+1.1%).

### 6.5 Individual Feature Weights vs. Averaging
**Reason:** The meta-learner discovered feature importance varies dramatically (ks_stat: 17% vs ansari: 0.16%). Using individual weights leverages this discovery.

### 6.6 Feature Normalization
**Reason:** Test scores are [0, 1] but MAD/Huber differences have arbitrary scale. Min-max normalization with absolute value ensures all features are comparable.

---

## 7. Key Results

### 7.1 Individual Model Performance
| Model | OOF AUC | Notes |
|-------|---------|-------|
| XGBoost (Calibrated) | 0.6723 | +1.1% from calibration |
| Siamese GRU | 0.6286 | Bidirectional + Attention |
| KS Statistic | 0.5989 | Best single econometric test |
| Econometric Composite | 0.5986 | Average of 8 tests |

### 7.2 Ensemble Performance
| Configuration | AUC |
|--------------|-----|
| Original (equal weights) | 0.6725 |
| Learned Weights (stacking) | **0.6922** |
| Improvement | +2.9% |

### 7.3 Learned Ensemble Weights
| Component | Weight |
|-----------|--------|
| XGBoost | 37.05% |
| Siamese GRU | 33.43% |
| ks_stat | 17.23% |
| wasserstein | 4.89% |
| mannwhitney | 2.23% |
| mad_diff | 2.02% |
| levene | 1.35% |
| mood | 1.29% |
| huber_diff | 0.35% |
| ansari | 0.16% |

### 7.4 Error Analysis
| Metric | Value |
|--------|-------|
| Overall Accuracy | 59.0% |
| False Positive Rate | 26.6% |
| False Negative Rate | 14.5% |
| Predictions near 0.5 (±0.1) | 12.2% → 11.6% (after calibration) |

---

## 8. Key Assumptions

1. **Stationarity within periods:** The data-generating process is stable within each period, with changes only at the boundary.

2. **Independence of series:** Each time series is independently sampled (no cross-series dependencies).

3. **Synthetic data representativeness:** The synthetic data from ADIA Lab accurately represents real-world structural break scenarios.

4. **Fixed boundary:** The breakpoint location is known (between Period 0 and Period 1), not to be detected.

5. **Binary outcome:** Structural breaks are binary (present/absent), not graded.

6. **Feature informativeness:** Statistical differences in moments, distributions, and robust measures indicate structural breaks.

7. **Model transferability:** Models trained locally will perform similarly on the platform's test data.

---

## 9. Conclusions

1. **Machine learning adds value:** XGBoost + GRU ensemble (0.6922) significantly outperforms best single test (ks_stat: 0.5989).

2. **Robust statistics matter:** For heavy-tailed data, MAD and Huber features provide more reliable signals than mean/std.

3. **Ensemble diversity helps:** Combining feature-based (XGBoost), sequence-based (GRU), and distribution-based (KS, MW) methods captures complementary signals.

4. **Calibration improves performance:** Platt Scaling reduces uncertain predictions and improves ranking.

5. **Meta-learning finds optimal weights:** Stacking with Logistic Regression discovers feature importance automatically.

---

## 10. Future Work

1. **Bayesian Online Change Point Detection** for uncertainty quantification
2. **Hidden Markov Models** for regime-switching scenarios
3. **Transformer architectures** for longer-range dependencies
4. **PELT algorithm** for detecting multiple change points
5. **Robust loss functions** (Huber loss) during XGBoost training

---

## Appendix: File Structure

```
submission_with_models.zip/
├── submission_notebook.ipynb
├── scaler.joblib
├── pca.joblib
├── selected_features.joblib
├── xgb_fold_[0-4].joblib
└── dl_fold_[0-4].pth
```

**Total Submission Size:** 5.98 MB
