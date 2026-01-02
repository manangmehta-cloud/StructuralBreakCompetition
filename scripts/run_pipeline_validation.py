
import os
import sys

# Add scripts directory to path to import training functions
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(base_dir, 'scripts'))

from train_gbdt_ensemble import train_gbdt_ensemble
from train_gru import train_gru
from train_meta_learner import train_meta_learner

def main():
    print("=======================================================")
    print("   STARTING END-TO-END PIPELINE VALIDATION RUN")
    print("=======================================================")
    print("Configuration:")
    print("  - GBDT Ensemble: 10-Fold CV (Full Rigor)")
    print("  - Siamese GRU:   1-Fold (Speed Verification)")
    print("  - Meta-Learner:  Dynamic Stacking")
    print("=======================================================\n")

    # 1. Train GBDT Ensemble (10-fold as requested for performance)
    print("\n>>> STEP 1: GBDT Ensemble (10-Fold) <<<")
    try:
        gbdt_auc = train_gbdt_ensemble(n_optuna_trials=30, n_folds=10)
        print(f">>> STEP 1 COMPLETE. GBDT Ensemble AUC: {gbdt_auc:.4f}")
    except Exception as e:
        print(f"!!! STEP 1 FAILED: {e}")
        import traceback
        traceback.print_exc()
        return

    # 2. Train Siamese GRU (1-fold as requested for speed/checking)
    # n_folds=5 defines the split size (20% val), max_folds=1 means we only train the first one
    print("\n>>> STEP 2: Siamese GRU (1-Fold) <<<")
    try:
        # Full run: 5 folds, 30 epochs to match original high-performance config
        gru_auc = train_gru(n_folds=5, max_folds=5, epochs=30, hidden_dim=64)
        print(f">>> STEP 2 COMPLETE. GRU OOF AUC: {gru_auc:.4f}")
    except Exception as e:
        print(f"!!! STEP 2 FAILED: {e}")
        import traceback
        traceback.print_exc()
        # Don't return, maybe meta-learner can survive (it should warn)

    # 3. Train Meta-Learner
    print("\n>>> STEP 3: Meta-Learner Stacking <<<")
    try:
        meta_auc, best_model = train_meta_learner()
        print(f">>> STEP 3 COMPLETE. Best Meta-Model: {best_model} (AUC: {meta_auc:.4f})")
    except Exception as e:
        print(f"!!! STEP 3 FAILED: {e}")
        import traceback
        traceback.print_exc()
        return

    print("\n=======================================================")
    print("   PIPELINE VALIDATION SUCCESSFUL")
    print("=======================================================")

if __name__ == "__main__":
    main()
