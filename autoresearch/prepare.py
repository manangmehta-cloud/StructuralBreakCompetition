"""
One-time data preparation for structural break autoresearch experiments.
Loads X_train/y_train, extracts features, caches raw sequence pairs for the
Siamese GRU, and does a stratified train/val split.

Usage:
    python prepare.py

Cached data is stored in `_cache/` alongside this script.

DO NOT MODIFY — fixed evaluation, data split, and loading utilities.
Only train.py is modified during experiments.
"""

import os
import sys
import time
import pickle

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# ---------------------------------------------------------------------------
# Constants (fixed — do not modify)
# ---------------------------------------------------------------------------

REPO_ROOT   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR    = os.path.join(REPO_ROOT, "data")
FEATURE_SRC = os.path.join(REPO_ROOT, "submission_meta", "features.py")
CACHE_DIR   = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_cache")

# Validation split: 4-fold stratified group k-fold, fold 3 = held-out val.
VAL_FOLD  = 3
N_FOLDS   = 4

# Fixed time budget for training in train.py (5 minutes).
TIME_BUDGET = 300

# GRU sequence length cap (per segment).
GRU_MAX_LEN = 100

# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def _load_feature_extractor():
    import importlib.util
    spec = importlib.util.spec_from_file_location("features", FEATURE_SRC)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.extract_features_with_contagion


def build_features(X_raw: pd.DataFrame) -> pd.DataFrame:
    extract = _load_feature_extractor()
    feats = extract(X_raw, n_pc_components=10)
    feats = feats.fillna(0).replace([np.inf, -np.inf], 0)
    feats.columns = feats.columns.astype(str)
    return feats


# ---------------------------------------------------------------------------
# Raw sequence extraction for Siamese GRU
# ---------------------------------------------------------------------------

def _pad_seq(seq: np.ndarray, max_len: int, is_pre: bool) -> np.ndarray:
    """Pad / truncate a 1-D sequence to max_len."""
    if len(seq) > max_len:
        return seq[-max_len:] if is_pre else seq[:max_len]
    return np.pad(seq, (max_len - len(seq), 0), mode="constant")


def build_sequence_pairs(X_raw: pd.DataFrame, ids: np.ndarray, max_len: int = GRU_MAX_LEN):
    """
    For each id in `ids`, extract (v0, v1) padded sequences.
    Uses a pre-built groupby for speed.
    Returns:
        seq_pairs  — float32 array of shape (N, 2, max_len)
        valid_ids  — ids for which pairs were built
    """
    # Build lookup: id -> sub-dataframe (done once)
    grouped = {uid: grp for uid, grp in X_raw.groupby("id")}

    pairs, valid = [], []
    for uid in ids:
        try:
            group = grouped.get(uid)
            if group is None:
                continue
            v0 = group.loc[group["period"] == 0, "value"].values
            v1 = group.loc[group["period"] == 1, "value"].values
            if len(v0) == 0 or len(v1) == 0:
                continue
            combined = np.concatenate([v0, v1])
            mu, sigma = np.mean(combined), np.std(combined) + 1e-6
            v0 = (v0 - mu) / sigma
            v1 = (v1 - mu) / sigma
            s0 = _pad_seq(v0, max_len, is_pre=True)
            s1 = _pad_seq(v1, max_len, is_pre=False)
            pairs.append(np.stack([s0, s1]))
            valid.append(uid)
        except Exception:
            continue

    if not pairs:
        return np.empty((0, 2, max_len), dtype=np.float32), np.array([])
    return np.array(pairs, dtype=np.float32), np.array(valid)


# ---------------------------------------------------------------------------
# Runtime utilities imported by train.py
# ---------------------------------------------------------------------------

def load_cache():
    """
    Returns:
        X_train, y_train  — feature matrix + labels for training
        X_val,   y_val    — feature matrix + labels for validation
        feature_names     — list of feature column names
        seq_train         — dict with keys 'pairs' (N,2,L) and 'ids' for train set
        seq_val           — dict with keys 'pairs' (N,2,L) and 'ids' for val set
    """
    cache_file = os.path.join(CACHE_DIR, "dataset.pkl")
    if not os.path.exists(cache_file):
        raise FileNotFoundError(
            f"Cache not found at {cache_file}. "
            "Please run `python prepare.py` first."
        )
    with open(cache_file, "rb") as f:
        data = pickle.load(f)
    return (
        data["X_train"], data["y_train"],
        data["X_val"],   data["y_val"],
        data["feature_names"],
        data["seq_train"],
        data["seq_val"],
    )


def evaluate_auc(proba: np.ndarray, y_val: np.ndarray) -> float:
    """
    Fixed evaluation function — DO NOT MODIFY.
    Higher is better (target: >0.87).
    """
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y_val, proba)


# ---------------------------------------------------------------------------
# Main: build and cache the full dataset
# ---------------------------------------------------------------------------

def main():
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_file = os.path.join(CACHE_DIR, "dataset.pkl")

    if os.path.exists(cache_file):
        print(f"Cache already exists at {cache_file}")
        print("Delete it and re-run to rebuild from scratch.")
        return

    # 1. Load raw data -------------------------------------------------------
    print("Loading raw data...")
    t0 = time.time()
    X_raw = pd.read_parquet(os.path.join(DATA_DIR, "X_train.parquet"))
    y_raw = pd.read_parquet(os.path.join(DATA_DIR, "y_train.parquet"))
    print(f"  X_train shape: {X_raw.shape}  ({time.time()-t0:.1f}s)")

    label_col = "structural_breakpoint" if "structural_breakpoint" in y_raw.columns else y_raw.columns[0]
    y_series  = y_raw[label_col].astype(int)

    if "id" in X_raw.columns:
        id_col = X_raw["id"]
    else:
        id_col = pd.Series(X_raw.index.get_level_values("id"), index=X_raw.index)

    # 2. Extract GBDT features -----------------------------------------------
    print("\nExtracting features (this takes ~10–20 minutes)...")
    t1 = time.time()
    feats = build_features(X_raw)
    print(f"  Features shape: {feats.shape}  ({time.time()-t1:.1f}s)")

    # feats.index is the unique ID (extract_features groups by id)
    # y_raw is indexed by id; reindex on feats.index gives per-id labels.
    y_aligned   = y_series.reindex(feats.index)
    ids_aligned = pd.Series(feats.index, index=feats.index)  # id -> id (identity)

    # 3. Train / val split ---------------------------------------------------
    print(f"\nSplitting (StratifiedGroupKFold, n_splits={N_FOLDS}, val_fold={VAL_FOLD})...")
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

    X_np = feats.values.astype(np.float32)
    y_np = y_aligned.values.astype(np.int32)
    g_np = ids_aligned.values

    train_idx = val_idx = None
    for fold_i, (tr, va) in enumerate(sgkf.split(X_np, y_np, g_np)):
        if fold_i == VAL_FOLD:
            train_idx, val_idx = tr, va
            break

    X_tr, y_tr = X_np[train_idx], y_np[train_idx]
    X_va, y_va = X_np[val_idx],   y_np[val_idx]
    print(f"  Train: {X_tr.shape[0]} samples  (pos_rate={y_tr.mean():.3f})")
    print(f"  Val:   {X_va.shape[0]} samples  (pos_rate={y_va.mean():.3f})")

    # 4. Extract raw sequence pairs for GRU ----------------------------------
    # feats.index IS the id (extract_features groups by id and uses it as index)
    # train_idx / val_idx are positional indices into feats; map back to id values.
    feat_ids   = feats.index.values          # array of integer IDs (0..10000)
    train_ids  = np.unique(feat_ids[train_idx])
    val_ids    = np.unique(feat_ids[val_idx])
    print(f"  train_ids: {len(train_ids)} unique IDs  val_ids: {len(val_ids)} unique IDs")

    print(f"\nBuilding raw sequence pairs for GRU...")
    t2 = time.time()
    train_pairs, train_valid_ids = build_sequence_pairs(X_raw, train_ids)
    val_pairs,   val_valid_ids   = build_sequence_pairs(X_raw, val_ids)
    print(f"  Train pairs: {train_pairs.shape}  Val pairs: {val_pairs.shape}  ({time.time()-t2:.1f}s)")

    # Build label lookup for raw-sequence splits
    # y is indexed by the id; use the per-id label (all rows for an id share one label)
    id_to_label = {}
    for uid, lbl in zip(ids_aligned.values, y_aligned.values):
        id_to_label[uid] = int(lbl)

    train_seq_y = np.array([id_to_label.get(uid, 0) for uid in train_valid_ids], dtype=np.int32)
    val_seq_y   = np.array([id_to_label.get(uid, 0) for uid in val_valid_ids],   dtype=np.int32)

    # 5. Save cache ----------------------------------------------------------
    data = {
        "X_train":      X_tr,
        "y_train":      y_tr,
        "X_val":        X_va,
        "y_val":        y_va,
        "feature_names": list(feats.columns),
        "seq_train": {
            "pairs": train_pairs,
            "ids":   train_valid_ids,
            "y":     train_seq_y,
        },
        "seq_val": {
            "pairs": val_pairs,
            "ids":   val_valid_ids,
            "y":     val_seq_y,
        },
    }
    with open(cache_file, "wb") as f:
        pickle.dump(data, f, protocol=4)

    print(f"\nCached to {cache_file}")
    print(f"Total prep time: {time.time()-t0:.1f}s")
    print("\nDone! Ready to run `python train.py`.")


if __name__ == "__main__":
    main()
