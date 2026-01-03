import sys
sys.path.insert(0, 'submission_final_v2')
from features import extract_features_with_contagion
import pandas as pd

# Test with enough IDs
df = pd.read_parquet('data/X_train.parquet', engine='fastparquet')
print(f"Data shape: {df.shape}")

# Get first 100 complete IDs
if 'id' in df.columns:
    ids = df['id'].unique()[:100]
    subset = df[df['id'].isin(ids)]
else:
    ids = df.index.get_level_values('id').unique()[:100]
    subset = df.loc[df.index.get_level_values('id').isin(ids)]

print(f"Testing with {len(ids)} IDs, {len(subset)} rows")

feats = extract_features_with_contagion(subset)
print(f"Feature count: {feats.shape[1]}")
print(f"Rows with features: {len(feats)}")
if feats.shape[1] > 0:
    print(f"Sample columns: {list(feats.columns[:15])}")
