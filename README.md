# Structural Break Detection - ADIA Lab Challenge

📄 **[Research Writeup](Research_Writeup.md)** - Detailed methodology, experiments, and results
## Quick Start

### Prerequisites
```bash
pip install -r requirements.txt
```

### Run Local Evaluation
```bash
python scripts/evaluate_local.py
```

### Train Full 5-Fold Ensemble (takes ~2 hours)
```bash
python scripts/train_kfold_all.py
```

---

## Project Structure

```
StructuralBreak/
├── README.md                                         # This file
├── requirements.txt                                  # Dependencies
│
├── data/
│   ├── X_train.parquet                              # Training features
│   └── y_train.parquet                              # Training labels
│
├── scripts/
│   ├── train_gbdt_ensemble.py                       # GBDT training (LGB+XGB+CB)
│   ├── train_gru.py                                 # Siamese GRU training
│   ├── train_meta_learner.py                        # Meta-learner stacking
│   ├── generate_meta_notebook.py                    # Submission notebook generator
│   └── run_pipeline_validation.py                   # Pipeline orchestration
│
├── submission/
│   ├── features.py                                  # Feature extraction (202 features)
│   ├── train_dl.py                                  # GRU model training
│   ├── lgb_models.joblib                            # 10 LightGBM models
│   ├── xgb_models.joblib                            # 10 XGBoost models
│   ├── cb_models.joblib                             # 10 CatBoost models
│   ├── dl_fold_[0-9].pth                            # GRU model weights
│   ├── meta_learner.joblib                          # Trained meta-learner
│   └── cluster_params.joblib                        # Cluster thresholds
│
└── submission_final.zip                             # CrunchDAO submission
```

---

## System Architecture

```mermaid
graph TD
    %% Data Ingestion
    subgraph DataIngestion ["Data Ingestion"]
        RawData["Raw Time Series<br/>(Parquet)"] --> Preprocessing["Preprocessing<br/>(Scaling, Padding)"]
        Preprocessing --> X_train
        Preprocessing --> X_test
    end

    %% Feature Engineering
    subgraph FeatureEngineering ["Feature Engineering (202 features)"]
        X_train --> BaseFeats["Base Features<br/>(Moments, Diffs)"]
        X_train --> AdvFeats["Advanced Features<br/>(Wasserstein, Entropy, Hurst)"]
        X_train --> PCFeats["PC Contagion<br/>(19 Features)"]
        
        BaseFeats --> FeatureMatrix["Feature Matrix<br/>(202 Features)"]
        AdvFeats --> FeatureMatrix
        PCFeats --> FeatureMatrix
        
        X_train --> TimeSeriesPairs["Time Series Pairs<br/>(Siamese Input)"]
    end

    %% Base Models
    subgraph BaseModels ["Base Models (Level 0)"]
        direction TB
        
        FeatureMatrix --> LGB["LightGBM (10-fold)<br/>AUC: 0.7422"]
        FeatureMatrix --> XGB["XGBoost (10-fold)<br/>AUC: 0.7384"]
        FeatureMatrix --> CB["CatBoost (10-fold)<br/>AUC: 0.7301"]
        TimeSeriesPairs --> GRU["Siamese GRU<br/>AUC: 0.7144"]
        
        LGB --> GBDT_OOF["GBDT Ensemble<br/>AUC: 0.7442"]
        XGB --> GBDT_OOF
        CB --> GBDT_OOF
        GRU --> GRU_OOF["GRU OOF Preds"]
        
        FeatureMatrix --> EconScore["Econometric Score<br/>AUC: 0.6056"]
    end

    %% Meta-Learner Prep
    subgraph MetaPrep ["Meta-Features"]
        FeatureMatrix --> ClusterEngine["Cluster Engine<br/>(11 Soft Memberships)"]
        
        ClusterEngine --> SoftMem["Volatility, Distance<br/>Tail Risk Clusters"]
        
        GBDT_OOF --> MetaFeats["Meta-Feature Matrix"]
        GRU_OOF --> MetaFeats
        EconScore --> MetaFeats
        SoftMem --> MetaFeats
        
        MetaFeats --> Interactions["Interaction Features<br/>(GBDT×Cluster, GRU×Cluster)"]
    end

    %% Meta-Learner
    subgraph MetaLearner ["Meta-Learner (Level 1)"]
        Interactions --> Logistic["Logistic Regression<br/>AUC: 0.7899"]
        Interactions --> LGB_Meta["LightGBM Meta<br/>AUC: 0.7856"]
        Interactions --> CB_Meta["CatBoost Meta<br/>AUC: 0.7889"]
        
        Logistic --> BestMeta["Best: Logistic<br/>(+4.57% vs GBDT)"]
        LGB_Meta --> BestMeta
        CB_Meta --> BestMeta
    end

    %% Inference
    subgraph Inference ["Inference"]
        BestMeta --> FinalPreds["Final Predictions"]
        FinalPreds --> Submission["submission_notebook.ipynb"]
        
        style BestMeta fill:#f9f,stroke:#333
        style Submission fill:#bfb,stroke:#333
    end
```

---

## Key Results

| Model | OOF AUC |
|-------|---------|
| LightGBM | 0.7422 |
| XGBoost | 0.7384 |
| CatBoost | 0.7301 |
| GBDT Ensemble (Avg) | 0.7442 |
| Siamese GRU | 0.7144 |
| **Meta-Learner (LR)** | **0.7899** |

**Improvement over GBDT baseline: +4.57%**

---

## Methodology Highlights

### 1. Domain-Aware Feature Engineering (74 features)
- **Robust Statistics**: MAD, Huber M-estimator (for kurtosis=17.4 data)
- **Distributional Tests**: KS, Wasserstein, Energy Distance
- **Econometric Tests**: Mann-Whitney, Levene, Ansari-Bradley, Mood
- **Time Series Features**: ACF, rolling stats, zero-crossing rate

### 2. Ensemble Architecture
- **XGBoost**: Gradient-boosted trees with Platt scaling calibration
- **Siamese GRU**: Bidirectional RNN with attention for raw sequences
- **Stacking**: Logistic regression meta-learner for optimal weighting

### 3. Key Design Decisions
- Removed t-test (unreliable for heavy-tailed data)
- Used 5-fold stratified CV for robust evaluation
- Applied probability calibration for improved ranking

---

## Running the Code

### Prerequisites
```bash
pip install -r requirements.txt
```

### Step 1: Train GBDT Ensemble (LightGBM + XGBoost + CatBoost)
```bash
python -c "from scripts.train_gbdt_ensemble import train_gbdt_ensemble; train_gbdt_ensemble(n_optuna_trials=10, n_folds=10)"
```
- Optuna hyperparameter tuning for each GBDT variant
- 10-fold cross-validation with early stopping
- **OOF AUC: ~0.7442**

### Step 2: Train GRU Model
```bash
python submission/train_dl.py data/X_train.parquet data/y_train.parquet submission/dl_model.pth
```
Then copy to fold files:
```powershell
foreach ($i in 0..9) { Copy-Item submission\dl_model.pth -Destination "submission\dl_fold_$i.pth" -Force }
```
- Siamese GRU with attention mechanism
- 30 epochs, 80/20 stratified split
- **Val Accuracy: ~74.86%**

### Step 3: Train Meta-Learner
```bash
python -c "from scripts.train_meta_learner import train_meta_learner; train_meta_learner()"
```
- Combines GBDT + GRU + Econometric predictions
- Uses cluster-based soft memberships
- Trains Logistic Regression, LightGBM, and CatBoost meta-learners
- **OOF AUC: 0.7899** (+4.57% over GBDT)

### Generate Submission Notebook
```bash
python scripts/generate_meta_notebook.py
```

---

## Contact

This work was completed for the ADIA Lab Structural Break Challenge (CrunchDAO).

**Technical Stack**: Python, XGBoost, PyTorch, scikit-learn, scipy
