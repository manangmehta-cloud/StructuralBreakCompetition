"""
Local inference test for CrunchDAO submission.
"""
import sys
sys.path.insert(0, 'StructuralBreak/submission')
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

print('='*60)
print('LOCAL INFERENCE TEST')
print('='*60)

# Load sample data
print('\n1. Loading sample data...')
X_test = pd.read_parquet('StructuralBreak/data/X_test.reduced.parquet', engine='fastparquet').reset_index()
n_series = len(X_test['id'].unique())
print(f'   Loaded {n_series} series')

# Run inference
print('\n2. Running inference...')
from infer import infer
model_dir = 'StructuralBreak/submission'

predictions = infer(X_test, model_dir)

print('\n3. Results:')
print(f'   Predictions shape: {predictions.shape}')
print(f'   Mean: {predictions.mean():.4f}')
print(f'   Std: {predictions.std():.4f}')
print(f'   Min: {predictions.min():.4f}')
print(f'   Max: {predictions.max():.4f}')
print(f'   NaN count: {predictions.isna().sum()}')

# Check distribution
print('\n   Distribution:')
low = (predictions < 0.3).sum()
mid = ((predictions >= 0.3) & (predictions <= 0.7)).sum()
high = (predictions > 0.7).sum()
print(f'   < 0.3: {low} ({low/len(predictions)*100:.1f}%)')
print(f'   0.3-0.7: {mid} ({mid/len(predictions)*100:.1f}%)')
print(f'   > 0.7: {high} ({high/len(predictions)*100:.1f}%)')

print('\n' + '='*60)
if predictions.isna().sum() == 0:
    print('LOCAL TEST PASSED!')
else:
    print('WARNING: NaN predictions!')
print('='*60)
