# Structural Break Detection - Feature Backlog

## Current Status (as of Dec 28, 2025)
- **Stacked AUC:** 0.7317
- **Features Implemented:** 134 (92 after correlation filter)
- **Feature Categories:** 21

---

## � FUTURE WORK: Causal Framework Features

### High Priority

| Feature | Description | Implementation |
|---------|-------------|----------------|
| **Granger Causality Diff** | Change in predictability structure | `statsmodels.tsa.stattools.grangercausalitytests` |
| **AR Residual Variance Diff** | Predictability breakdown detection | `AutoReg` model residual comparison |
| **Trend DiD** | Difference-in-differences on slopes | Linear regression on boundary window |
| **Transfer Entropy Diff** | Information flow change | `pyinform` library |

### Medium Priority

| Feature | Description | Implementation |
|---------|-------------|----------------|
| **Granger F-stat Diff** | Explicit test statistic | Per-lag F-statistics |
| **VAR Coefficient Change** | Vector autoregression structure | `statsmodels.tsa.api.VAR` |
| **Intervention Effect** | DoWhy-style causal effect | `dowhy` library |

### Low Priority (Complex)

| Feature | Description | Notes |
|---------|-------------|-------|
| **PC Algorithm DAG Distance** | Causal graph structure change | Requires `causallearn` |
| **FCI/GES Algorithms** | More robust causal discovery | High computational cost |

---

## 🧪 Other Future Directions

### Bayesian Methods
| Feature | Description |
|---------|-------------|
| BOCPD Score | Bayesian Online Change Point Detection |
| PELT Algorithm | Pruned Exact Linear Time |

### Deep Learning Improvements
| Idea | Description |
|------|-------------|
| Feature-aware GRU | Pass extracted features to GRU |
| Transformer | Replace GRU with attention-based model |
| CNN 1D | Julian Mukaj's approach |

### Ensemble Improvements
| Idea | Description |
|------|-------------|
| LightGBM + CatBoost | Add more GBDT variants (Julian used 3) |
| 10-Fold Bagging | Increase from 5 to 10 folds |
| Neural Ensemble Weights | Replace logistic with neural meta-learner |

---

## � CAUSAL INFERENCE: Feature → Prediction Understanding

### DoWhy Framework Integration

```python
import dowhy
from dowhy import CausalModel

# Define causal graph: Features → Structural Break Prediction
model = CausalModel(
    data=features_df,
    treatment='cv_diff',  # Feature we're analyzing
    outcome='structural_break',
    common_causes=['global_cv', 'ks_stat', 'wasserstein'],  # Confounders
)

# Identify causal effect
identified_estimand = model.identify_effect()

### 🔬 CAUSAL INFERENCE: Feature → Prediction Understanding

**High Priority (ADIA Lab Pivot):**
- [ ] **Transfer Entropy Diff:** Use `pyinform` to capture asymmetric information flow (asymmetry in entropy).
- [ ] **PCMCI+ (Tigramite):** Upgrade from PC to PCMCI+ to handle contemporaneous links and latent confounders better.
- [ ] **DoWhy Counterfactuals:** "What if feature X was intervened on?" simulations for robustness.

**Implemented:**
- [x] Feature-Level Causal Discovery (PC Algorithm via Tigramite)
- [x] Mechanism Stability Features (Chow Test, AR Diff)
- [x] Causal Interaction Scoring (LZ-ADF Divergence)

**Methods:**
| Method | Library | Purpose | Status |
|--------|---------|---------|--------|
| PC Algorithm | `tigramite` | Base DAG discovery | ✅ Done |
| PCMCI+ | `tigramite` | Advanced DAG (contemporaneous) | ⏳ High Prio |
| Transfer Entropy | `pyinform` | Information flow asymmetry | ⏳ High Prio |
| Counterfactuals | `dowhy` | Robustness/Interpretability | ⏳ High Prio |

#### 📉 CROSS-SECTIONAL CONTAGION (New Priority)
**Goal:** Capture systemic risk where breaks in one series trigger breaks in others.
- [ ] **Global Break Intensity:** Mean break probability across universe at time $t$ (requires time-alignment).
- [ ] **Sector Contagion:** Correlation of complexity spikes within sector peers.
- [ ] **Network Centrality:** Centrality of a stock in the "Break Correlation Graph".

### 🎲 UNCERTAINTY QUANTIFICATION (New Priority)
**Goal:** Distinguish between confident predictions and "don't knows".
- [ ] **Ensemble Variance (Epistemic):** STD of predictions across 10-fold models.
- [ ] **Entropy of Prediction (Aleatoric):** $-p \log p - (1-p) \log(1-p)$.
- [ ] **Monte Carlo Dropout:** Enable dropout at inference time for Bayesian uncertainty.

## 📊 Feature Importance & Selection History
relational

| Approach | Question Answered |
|----------|-------------------|
| **SHAP** | "How does feature X change prediction?" (correlational) |
| **DoWhy ATE** | "What is the causal effect of feature X?" (causal) |
| **Mediation Analysis** | "Does feature X cause Y through Z?" |
| **Instrumental Variables** | "What's the true effect controlling for confounders?" |

### Implementation Plan

1. **Phase 1: Feature DAG Discovery**
   - Run PC algorithm on feature set
   - Identify causal parents of prediction
   
2. **Phase 2: Treatment Effect Estimation**  
   - For each top feature, estimate causal effect on prediction
   - Compare with SHAP importance
   
3. **Phase 3: Refutation Testing**
   - Add random confounders
   - Placebo treatments
   - Subset data testing

### Why This Matters

| Benefit | Description |
|---------|-------------|
| **Interpretability** | Explain WHY model predicts structural break |
| **Robustness** | Features with causal effect are more stable |
| **Feature Selection** | Prune correlational-only features |
| **Domain Insight** | Understand true drivers of structural breaks |

---

## �📊 Performance Targets

| Current | Target | Gap |
|---------|--------|-----|
| 0.7317 | 0.80+ | +9% |
| 0.7317 | Julian's 0.8947 | +22% |
