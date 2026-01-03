"""
Vertex AI Custom Training Script for GRU with Optuna Tuning
5-fold stratified CV, AUC metric, early stopping
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import optuna
from google.cloud import storage
import joblib

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# ============================================================
# MODEL ARCHITECTURE
# ============================================================

class Attention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)
    
    def forward(self, encoder_outputs):
        attn_weights = torch.softmax(self.attn(encoder_outputs), dim=1)
        return torch.sum(attn_weights * encoder_outputs, dim=1)


class SiameseGRU(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=64, num_layers=2, dropout=0.3):
        super().__init__()
        self.encoder = nn.GRU(
            input_dim, hidden_dim, 
            batch_first=True, bidirectional=True, 
            num_layers=num_layers, dropout=dropout if num_layers > 1 else 0
        )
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
        return self.ln(self.attention(outputs))
    
    def forward(self, x0, x1):
        emb0, emb1 = self.forward_one(x0), self.forward_one(x1)
        combined = torch.cat([emb0, emb1, torch.abs(emb0 - emb1), emb0 * emb1], dim=1)
        return self.fc(combined).squeeze()


# ============================================================
# DATASET
# ============================================================

class TimeSeriesPairDataset(Dataset):
    def __init__(self, X_df, y_df, max_len=100):
        self.max_len = max_len
        
        if 'id' in X_df.columns:
            self.ids = X_df['id'].unique()
            grouper = X_df.groupby('id')
        else:
            self.ids = X_df.index.get_level_values('id').unique()
            grouper = X_df.groupby(level='id')
        
        self.X_pairs = []
        self.y_labels = []
        self.valid_ids = []
        
        for uid in self.ids:
            try:
                group = grouper.get_group(uid)
                v0 = group.loc[group['period'] == 0, 'value'].values
                v1 = group.loc[group['period'] == 1, 'value'].values
                
                if len(v0) == 0 or len(v1) == 0:
                    continue
                
                combined = np.concatenate([v0, v1])
                mean, std = np.mean(combined), np.std(combined) + 1e-6
                v0, v1 = (v0 - mean) / std, (v1 - mean) / std
                
                s0 = self._pad(v0, is_pre=True)
                s1 = self._pad(v1, is_pre=False)
                
                self.X_pairs.append(np.stack([s0, s1]))
                
                if uid in y_df.index:
                    label = y_df.loc[uid, 'structural_breakpoint'] if 'structural_breakpoint' in y_df.columns else y_df.loc[uid].iloc[0]
                else:
                    label = 0
                self.y_labels.append(float(label))
                self.valid_ids.append(uid)
                
            except Exception:
                continue
        
        self.X_pairs = torch.tensor(np.array(self.X_pairs, dtype=np.float32))
        self.y_labels = torch.tensor(np.array(self.y_labels, dtype=np.float32))
        self.valid_ids = np.array(self.valid_ids)
    
    def _pad(self, seq, is_pre):
        if len(seq) > self.max_len:
            return seq[-self.max_len:] if is_pre else seq[:self.max_len]
        elif len(seq) < self.max_len:
            pad = np.zeros(self.max_len - len(seq))
            return np.concatenate([pad, seq]) if is_pre else np.concatenate([seq, pad])
        return seq
    
    def __len__(self):
        return len(self.X_pairs)
    
    def __getitem__(self, idx):
        return self.X_pairs[idx, 0], self.X_pairs[idx, 1], self.y_labels[idx]


# ============================================================
# TRAINING FUNCTIONS
# ============================================================

def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0
    for x0, x1, y in loader:
        x0, x1, y = x0.to(device), x1.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x0, x1)
        if out.dim() == 0:
            out = out.unsqueeze(0)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y)
    return total_loss / len(loader.dataset)


def evaluate(model, loader):
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for x0, x1, y in loader:
            x0, x1, y = x0.to(device), x1.to(device), y.to(device)
            out = model(x0, x1)
            if out.dim() == 0:
                out = out.unsqueeze(0)
            all_preds.extend(out.cpu().numpy())
            all_targets.extend(y.cpu().numpy())
    return roc_auc_score(all_targets, all_preds), np.array(all_preds)


# ============================================================
# OPTUNA OBJECTIVE
# ============================================================

def create_objective(X_train, y_train, n_folds=5, max_epochs=15):
    """Create Optuna objective for hyperparameter tuning."""
    
    unique_ids = y_train.index.unique()
    id_labels = y_train.loc[unique_ids, 'structural_breakpoint'].values
    
    def objective(trial):
        # Hyperparameters to tune
        hidden_dim = trial.suggest_categorical('hidden_dim', [32, 64, 128])
        num_layers = trial.suggest_int('num_layers', 1, 3)
        dropout = trial.suggest_float('dropout', 0.1, 0.5)
        lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
        batch_size = trial.suggest_categorical('batch_size', [32, 64, 128])
        
        kf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        fold_aucs = []
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(unique_ids, id_labels)):
            train_ids = unique_ids[train_idx]
            val_ids = unique_ids[val_idx]
            
            X_train_fold = X_train[X_train['id'].isin(train_ids)]
            X_val_fold = X_train[X_train['id'].isin(val_ids)]
            y_train_fold = y_train.loc[train_ids]
            y_val_fold = y_train.loc[val_ids]
            
            train_ds = TimeSeriesPairDataset(X_train_fold, y_train_fold)
            val_ds = TimeSeriesPairDataset(X_val_fold, y_val_fold)
            
            train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
            val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
            
            model = SiameseGRU(hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout).to(device)
            optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
            criterion = nn.BCELoss()
            
            best_auc = 0
            patience_counter = 0
            
            for epoch in range(max_epochs):
                train_one_epoch(model, train_loader, optimizer, criterion)
                val_auc, _ = evaluate(model, val_loader)
                
                if val_auc > best_auc:
                    best_auc = val_auc
                    patience_counter = 0
                else:
                    patience_counter += 1
                
                if patience_counter >= 5:
                    break
            
            fold_aucs.append(best_auc)
            
            # Report intermediate value for pruning
            trial.report(np.mean(fold_aucs), fold)
            if trial.should_prune():
                raise optuna.TrialPruned()
        
        return np.mean(fold_aucs)
    
    return objective


# ============================================================
# MAIN TRAINING FUNCTION
# ============================================================

def train_gru_vertex(bucket_name, n_optuna_trials=20, n_folds=5, max_epochs=20):
    """
    Full training pipeline for Vertex AI:
    1. Download data from GCS
    2. Run Optuna tuning
    3. Train final models with best params
    4. Upload models to GCS
    """
    print(f"=== GRU Training on Vertex AI ===")
    print(f"Optuna trials: {n_optuna_trials}, Folds: {n_folds}, Max epochs: {max_epochs}\n")
    
    # Download data from GCS
    print("Downloading data from Cloud Storage...")
    client = storage.Client()
    bucket = client.bucket(bucket_name)
    
    os.makedirs('/tmp/data', exist_ok=True)
    bucket.blob('data/X_train.parquet').download_to_filename('/tmp/data/X_train.parquet')
    bucket.blob('data/y_train.parquet').download_to_filename('/tmp/data/y_train.parquet')
    
    X_train = pd.read_parquet('/tmp/data/X_train.parquet')
    y_train = pd.read_parquet('/tmp/data/y_train.parquet')
    print(f"Loaded {len(X_train)} rows, {len(y_train)} labels")
    
    unique_ids = y_train.index.unique()
    id_labels = y_train.loc[unique_ids, 'structural_breakpoint'].values
    print(f"Unique IDs: {len(unique_ids)}, Positive rate: {id_labels.mean():.2%}\n")
    
    # Optuna tuning
    print(f"--- Optuna Hyperparameter Tuning ({n_optuna_trials} trials) ---")
    objective = create_objective(X_train, y_train, n_folds=n_folds, max_epochs=15)
    
    study = optuna.create_study(direction='maximize', pruner=optuna.pruners.MedianPruner())
    study.optimize(objective, n_trials=n_optuna_trials, show_progress_bar=True)
    
    print(f"\nBest trial AUC: {study.best_value:.4f}")
    print(f"Best params: {study.best_params}")
    
    best_params = study.best_params
    
    # Train final models with best params
    print(f"\n--- Training Final {n_folds}-Fold Models ---")
    kf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    
    oof_preds = np.full(len(unique_ids), np.nan)
    models = []
    fold_aucs = []
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(unique_ids, id_labels)):
        print(f"\nFold {fold+1}/{n_folds}")
        
        train_ids = unique_ids[train_idx]
        val_ids = unique_ids[val_idx]
        
        X_train_fold = X_train[X_train['id'].isin(train_ids)]
        X_val_fold = X_train[X_train['id'].isin(val_ids)]
        y_train_fold = y_train.loc[train_ids]
        y_val_fold = y_train.loc[val_ids]
        
        train_ds = TimeSeriesPairDataset(X_train_fold, y_train_fold)
        val_ds = TimeSeriesPairDataset(X_val_fold, y_val_fold)
        
        train_loader = DataLoader(train_ds, batch_size=best_params['batch_size'], shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=best_params['batch_size'], shuffle=False)
        
        model = SiameseGRU(
            hidden_dim=best_params['hidden_dim'],
            num_layers=best_params['num_layers'],
            dropout=best_params['dropout']
        ).to(device)
        
        optimizer = optim.Adam(model.parameters(), lr=best_params['lr'], weight_decay=1e-5)
        criterion = nn.BCELoss()
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
        
        best_auc = 0
        best_state = None
        patience_counter = 0
        
        for epoch in range(max_epochs):
            train_loss = train_one_epoch(model, train_loader, optimizer, criterion)
            val_auc, val_preds = evaluate(model, val_loader)
            scheduler.step(val_auc)
            
            if val_auc > best_auc:
                best_auc = val_auc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
            
            if (epoch + 1) % 5 == 0:
                print(f"  Epoch {epoch+1}: Loss={train_loss:.4f}, Val AUC={val_auc:.4f} (best={best_auc:.4f})")
            
            if patience_counter >= 7:
                print(f"  Early stopping at epoch {epoch+1}")
                break
        
        # Save best model
        model.load_state_dict(best_state)
        models.append(best_state)
        
        # OOF predictions
        _, val_preds = evaluate(model, val_loader)
        for i, uid in enumerate(val_ds.valid_ids):
            uid_idx = np.where(unique_ids == uid)[0]
            if len(uid_idx) > 0:
                oof_preds[uid_idx[0]] = val_preds[i]
        
        fold_aucs.append(best_auc)
        print(f"  Fold {fold+1} Best AUC: {best_auc:.4f}")
    
    # Overall results
    valid_mask = ~np.isnan(oof_preds)
    overall_auc = roc_auc_score(id_labels[valid_mask], oof_preds[valid_mask])
    
    print(f"\n=== Final Results ===")
    print(f"Fold AUCs: {[f'{a:.4f}' for a in fold_aucs]}")
    print(f"Mean Fold AUC: {np.mean(fold_aucs):.4f}")
    print(f"Overall OOF AUC: {overall_auc:.4f}")
    
    # Save models to GCS
    print(f"\nUploading models to Cloud Storage...")
    os.makedirs('/tmp/models', exist_ok=True)
    
    for fold, state in enumerate(models):
        model_path = f'/tmp/models/dl_fold_{fold}.pth'
        torch.save(state, model_path)
        bucket.blob(f'models/dl_fold_{fold}.pth').upload_from_filename(model_path)
    
    # Save best params
    joblib.dump(best_params, '/tmp/models/gru_best_params.joblib')
    bucket.blob('models/gru_best_params.joblib').upload_from_filename('/tmp/models/gru_best_params.joblib')
    
    # Save OOF predictions
    joblib.dump({'oof_preds': oof_preds, 'unique_ids': unique_ids}, '/tmp/models/gru_oof_preds.joblib')
    bucket.blob('models/gru_oof_preds.joblib').upload_from_filename('/tmp/models/gru_oof_preds.joblib')
    
    print(f"Models saved to gs://{bucket_name}/models/")
    print(f"\n*** GRU OOF AUC: {overall_auc:.4f} ***")
    
    return overall_auc, best_params


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--bucket', type=str, required=True, help='GCS bucket name')
    parser.add_argument('--n_trials', type=int, default=20, help='Number of Optuna trials')
    parser.add_argument('--n_folds', type=int, default=5, help='Number of CV folds')
    parser.add_argument('--max_epochs', type=int, default=20, help='Max epochs per fold')
    args = parser.parse_args()
    
    train_gru_vertex(
        bucket_name=args.bucket,
        n_optuna_trials=args.n_trials,
        n_folds=args.n_folds,
        max_epochs=args.max_epochs
    )
