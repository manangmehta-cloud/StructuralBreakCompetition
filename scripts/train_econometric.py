"""
Compute and Evaluate Econometric Scores for Structural Break Detection

Econometric scores are unsupervised statistical tests that don't require training.
This script:
1. Computes all econometric score features
2. Evaluates their individual predictive power (AUC)
3. Learns optimal weights for combining them
4. Saves the weights to submission/econometric_weights.joblib
"""
import os
import sys
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import Ridge
from scipy.optimize import minimize

# Add submission dir to path
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(base_dir, 'submission'))

from features import extract_features_with_contagion as extract_features

# Econometric score columns (unsupervised statistical tests)
ECON_COLS = [
    'mannwhitney_score',  # Mann-Whitney U test
    'levene_score',       # Levene's test (variance equality)
    'ansari_score',       # Ansari-Bradley test (scale)
    'mood_score',         # Mood's test (scale)
    'ks_stat',            # Kolmogorov-Smirnov statistic
    'wasserstein',        # Wasserstein distance
    'mad_diff',           # Median Absolute Deviation difference
    'huber_diff',         # Huber M-estimator difference
    'cvm_stat',           # Cramer-von-Mises statistic
    'js_divergence',      # Jensen-Shannon divergence
    'kl_divergence',      # KL divergence
    'energy_dist',        # Energy distance
]

def train_econometric():
    print("=== Econometric Score Evaluation & Weight Learning ===\n")
    
    data_dir = os.path.join(base_dir, "data")
    submission_dir = os.path.join(base_dir, "submission")
    
    # Load data
    print("Loading data...")
    X_raw = pd.read_parquet(os.path.join(data_dir, "X_train.parquet"), engine='fastparquet', index=False)
    y_train = pd.read_parquet(os.path.join(data_dir, "y_train.parquet"), engine='fastparquet')
    
    # Extract features
    print("Extracting features...")
    features = extract_features(X_raw)
    
    # Align
    common_ids = features.index.intersection(y_train.index)
    X_feat = features.loc[common_ids]
    y_target = y_train.loc[common_ids, "structural_breakpoint"].astype(int)
    
    print(f"Dataset: {len(common_ids)} samples")
    
    # Find available econometric columns
    available_cols = [c for c in ECON_COLS if c in X_feat.columns]
    print(f"\nAvailable econometric features: {len(available_cols)}")
    
    # Evaluate individual AUCs
    print("\n--- Individual Score AUCs ---")
    individual_aucs = {}
    for col in available_cols:
        vals = X_feat[col].fillna(0.5)
        try:
            auc = roc_auc_score(y_target, vals)
            individual_aucs[col] = auc
            # Flip if AUC < 0.5 (feature inversely correlated)
            if auc < 0.5:
                auc = 1 - auc
                print(f"  {col:<20}: {auc:.4f} (inverted)")
            else:
                print(f"  {col:<20}: {auc:.4f}")
        except Exception as e:
            print(f"  {col:<20}: ERROR - {e}")
    
    # Prepare feature matrix
    econ_matrix = X_feat[available_cols].fillna(0.5).values
    
    # Simple average baseline
    simple_avg = econ_matrix.mean(axis=1)
    simple_auc = roc_auc_score(y_target, simple_avg)
    print(f"\nSimple Average AUC: {simple_auc:.4f}")
    
    # Learn optimal weights using Optuna-style direct optimization
    print("\n--- Learning Optimal Weights ---")
    
    def objective(weights):
        """Minimize negative AUC"""
        weights = np.abs(weights)  # Ensure positive
        weights = weights / weights.sum()  # Normalize
        combined = np.dot(econ_matrix, weights)
        auc = roc_auc_score(y_target, combined)
        return -auc  # Minimize negative AUC = maximize AUC
    
    # Initial weights (uniform)
    n_features = len(available_cols)
    initial_weights = np.ones(n_features) / n_features
    
    # Optimize
    result = minimize(
        objective,
        initial_weights,
        method='L-BFGS-B',
        bounds=[(0, 1) for _ in range(n_features)],
        options={'maxiter': 100}
    )
    
    optimal_weights = np.abs(result.x)
    optimal_weights = optimal_weights / optimal_weights.sum()
    
    # Evaluate optimized combination
    optimized_combined = np.dot(econ_matrix, optimal_weights)
    optimized_auc = roc_auc_score(y_target, optimized_combined)
    
    print(f"Optimized AUC: {optimized_auc:.4f}")
    
    print("\n--- Optimal Weights ---")
    weight_dict = {}
    for col, w in sorted(zip(available_cols, optimal_weights), key=lambda x: -x[1]):
        weight_dict[col] = float(w)
        print(f"  {col:<20}: {w:.4f} ({w*100:.1f}%)")
    
    # Save weights
    output = {
        'feature_names': available_cols,
        'weights': weight_dict,
        'optimized_auc': optimized_auc,
        'simple_avg_auc': simple_auc,
        'individual_aucs': individual_aucs
    }
    
    output_path = os.path.join(submission_dir, 'econometric_weights.joblib')
    joblib.dump(output, output_path)
    print(f"\n✅ Saved weights to {output_path}")
    
    return output

if __name__ == "__main__":
    train_econometric()
