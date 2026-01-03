"""
10-Fold Cross-Validated Siamese GRU for Structural Break Detection

Key fixes from original code:
- Proper 10-fold stratified CV at ID level (matching GBDT)
- AUC metric with scheduler mode='max'
- Early stopping with best model checkpointing
- Saves 10 models as dl_fold_{fold}.pth
- Saves OOF predictions to gru_oof_predictions.csv
- BCE loss (removed questionable AUC loss)
- Strict label checking (no silent 0)
"""
import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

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
            num_layers=num_layers, dropout=dropout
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
        x = x.unsqueeze(-1)  # (batch, seq_len, 1)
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
        
        # Get unique IDs
        if 'id' in X_df.columns:
            self.ids = X_df['id'].unique()
            grouper = X_df.groupby('id')
        else:
            self.ids = X_df.index.get_level_values('id').unique()
            grouper = X_df.groupby(level='id')
        
        # Parse pairs
        self.X_pairs = []
        self.y_labels = []
        self.valid_ids = []
        
        skipped_no_label = 0
        skipped_no_data = 0
        
        for uid in self.ids:
            try:
                group = grouper.get_group(uid)
                v0 = group.loc[group['period'] == 0, 'value'].values
                v1 = group.loc[group['period'] == 1, 'value'].values
                
                if len(v0) == 0 or len(v1) == 0:
                    skipped_no_data += 1
                    continue
                
                # Joint standardization
                combined = np.concatenate([v0, v1])
                mean, std = np.mean(combined), np.std(combined) + 1e-6
                v0, v1 = (v0 - mean) / std, (v1 - mean) / std
                
                # Pad/truncate
                s0 = self._pad(v0, is_pre=True)
                s1 = self._pad(v1, is_pre=False)
                
                self.X_pairs.append(np.stack([s0, s1]))
                
                # Strict label check
                if uid not in y_df.index:
                    skipped_no_label += 1
                    continue
                
                if 'structural_breakpoint' in y_df.columns:
                    label = y_df.loc[uid, 'structural_breakpoint']
                else:
                    label = y_df.loc[uid].iloc[0]
                    
                self.y_labels.append(float(label))
                self.valid_ids.append(uid)
                
            except Exception as e:
                skipped_no_data += 1
                continue
        
        self.X_pairs = torch.tensor(np.array(self.X_pairs, dtype=np.float32))
        self.y_labels = torch.tensor(np.array(self.y_labels, dtype=np.float32))
        self.valid_ids = np.array(self.valid_ids)
        
        if skipped_no_label > 0:
            print(f"  Warning: Skipped {skipped_no_label} IDs due to missing labels")
    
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
    
    auc = roc_auc_score(all_targets, all_preds)
    return auc, np.array(all_preds)


# ============================================================
# MAIN TRAINING FUNCTION
# ============================================================

def train_gru_ensemble(n_folds=10, epochs=30, hidden_dim=64, num_layers=2, dropout=0.3, lr=0.001, patience=10):
    """
    Train GRU ensemble with proper 10-fold stratified CV.
    
    Returns:
        overall_auc: OOF AUC across all folds
    """
    print(f"=== Training GRU Ensemble ({n_folds} folds, {epochs} epochs) ===\n")
    
    # Paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data")
    model_dir = os.path.join(base_dir, "submission")
    os.makedirs(model_dir, exist_ok=True)
    
    # Load data (NO index=False!)
    X_train = pd.read_parquet(os.path.join(data_dir, "X_train.parquet"), engine='fastparquet')
    y_train = pd.read_parquet(os.path.join(data_dir, "y_train.parquet"), engine='fastparquet')
    
    print(f"Loaded {len(X_train)} rows, {len(y_train)} labels")
    
    # Get unique IDs and their labels
    unique_ids = y_train.index.unique()
    id_labels = y_train.loc[unique_ids, 'structural_breakpoint'].values
    
    print(f"Unique IDs: {len(unique_ids)}, Positive rate: {id_labels.mean():.2%}")
    
    # Stratified K-Fold at ID level
    kf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    
    oof_predictions = []
    oof_ids = []
    oof_targets = []
    fold_aucs = []
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(unique_ids, id_labels)):
        print(f"\n--- Fold {fold+1}/{n_folds} ---")
        
        # Split by IDs
        train_ids = unique_ids[train_idx]
        val_ids = unique_ids[val_idx]
        
        # Filter data by IDs (check column vs index)
        if 'id' in X_train.columns:
            X_train_fold = X_train[X_train['id'].isin(train_ids)]
            X_val_fold = X_train[X_train['id'].isin(val_ids)]
        else:
            X_train_fold = X_train[X_train.index.get_level_values('id').isin(train_ids)]
            X_val_fold = X_train[X_train.index.get_level_values('id').isin(val_ids)]
            
        y_train_fold = y_train.loc[train_ids]
        y_val_fold = y_train.loc[val_ids]
        
        # Create datasets
        train_ds = TimeSeriesPairDataset(X_train_fold, y_train_fold)
        val_ds = TimeSeriesPairDataset(X_val_fold, y_val_fold)
        
        print(f"  Train: {len(train_ds)} samples, Val: {len(val_ds)} samples")
        
        train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
        
        # Initialize model
        model = SiameseGRU(input_dim=1, hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout).to(device)
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
        criterion = nn.BCELoss()
        
        # Fix: mode='max' for AUC
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=5, factor=0.5)
        
        # Training with early stopping
        best_auc = 0
        no_improve = 0
        best_state = None
        
        for epoch in range(epochs):
            train_loss = train_one_epoch(model, train_loader, optimizer, criterion)
            val_auc, val_preds = evaluate(model, val_loader)
            
            scheduler.step(val_auc)
            
            if val_auc > best_auc:
                best_auc = val_auc
                best_state = model.state_dict().copy()
                no_improve = 0
            else:
                no_improve += 1
            
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"  Epoch {epoch+1}: Loss={train_loss:.4f}, Val AUC={val_auc:.4f} (best={best_auc:.4f})")
            
            if no_improve >= patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break
        
        # Safety check if model never improved
        if best_state is None:
             print("  WARNING: Model never improved. Using final state.")
             best_state = model.state_dict()
        
        # Load best model and save
        model.load_state_dict(best_state)
        save_path = os.path.join(model_dir, f'dl_fold_{fold}.pth')
        torch.save(best_state, save_path)
        
        # Get OOF predictions for this fold's validation set
        _, val_preds = evaluate(model, val_loader)
        
        oof_predictions.append(val_preds)
        oof_ids.append(val_ds.valid_ids)
        oof_targets.append(val_ds.y_labels.cpu().numpy())
        
        fold_aucs.append(best_auc)
        print(f"  Fold {fold+1} Best AUC: {best_auc:.4f}")
    
    # Combine OOF predictions
    all_oof_ids = np.concatenate(oof_ids)
    all_oof_preds = np.concatenate(oof_predictions)
    all_oof_targets = np.concatenate(oof_targets)
    
    # Compute overall OOF AUC
    overall_auc = roc_auc_score(all_oof_targets, all_oof_preds)
    
    # Save OOF predictions to CSV
    oof_df = pd.DataFrame({
        'id': all_oof_ids,
        'gru_oof_pred': all_oof_preds,
        'target': all_oof_targets
    })
    oof_save_path = os.path.join(model_dir, 'gru_oof_predictions.csv')
    oof_df.to_csv(oof_save_path, index=False)
    
    print(f"\n=== GRU Results ===")
    print(f"Fold AUCs: {[f'{a:.4f}' for a in fold_aucs]}")
    print(f"Mean Fold AUC: {np.mean(fold_aucs):.4f}")
    print(f"Overall OOF AUC: {overall_auc:.4f}")
    print(f"Saved OOF predictions to {oof_save_path}")
    
    return overall_auc


if __name__ == "__main__":
    # Optimized hyperparameters
    train_gru_ensemble(n_folds=10, 
                       epochs=30, 
                       hidden_dim=128, 
                       num_layers=1, 
                       dropout=0.35, 
                       lr=0.001, 
                       patience=10)
