# PC Contagion Feature Calculation - Step by Step

## Step 1: Load Raw Time Series Data

Using **10 series** for demonstration

Raw data columns: `['id', 'time', 'value', 'period']`

**First series (id=10001)**:
- Period 0 (pre): 1448 observations
- Period 1 (post): 662 observations
- Sample values: `[ 0.0044  0.0035  0.0062 -0.001  -0.0023]`

## Step 2: Extract Per-Series Statistical Features

Feature matrix shape: **(10, 137)**
- Rows = 10 series
- Columns = 137 features

Sample feature names (first 10):
```
1. mean_diff
2. mean_abs_diff
3. mean_ratio
4. var_diff
5. var_abs_diff
6. var_ratio
7. skew_diff
8. skew_abs_diff
9. skew_ratio
10. kurtosis_diff
```

First series features (first 5):
| Feature | Value |
|---------|-------|
| mean_diff | 0.0003 |
| mean_abs_diff | 0.0003 |
| mean_ratio | -5.1029 |
| var_diff | 0.0001 |
| var_abs_diff | 0.0001 |

## Step 3: Standardize Features (mean=0, std=1)

Before standardization:
- `mean_diff`: mean=-0.0001, std=0.0007

After standardization:
- `mean_diff`: mean=0.0000, std=1.0000

Scaled feature matrix (first 3 series, first 5 features):
```
[[ 0.6507 -0.173  -0.3587  0.5083 -0.387 ]
 [-0.9173  0.6     0.3983 -0.0577  0.0395]
 [ 0.2626 -0.6507  0.0775  0.4368 -0.4591]]
```

## Step 4: Fit PCA to Find Principal Components

Number of components: **9**

### Explained Variance Ratio
| PC | Variance |
|----|----------|
| PC1 | 44.5% |
| PC2 | 15.4% |
| PC3 | 10.3% |
| PC4 | 8.7% |
| PC5 | 6.8% |

Loadings matrix shape: **(10, 9)**
- Rows = 10 series
- Columns = 9 principal components

### Loadings (how much each series loads on each PC)
| Series | PC1 | PC2 | PC3 | PC4 | PC5 |
|--------|-----|-----|-----|-----|-----|
| Series 0 | -4.59 | 2.74 | 7.16 | 5.52 | -4.25 |
| Series 1 | 5.77 | -5.09 | 1.19 | -6.67 | -5.56 |
| Series 2 | -7.47 | 3.72 | -5.51 | -0.68 | -1.12 |
| Series 3 | -2.30 | 0.47 | 3.16 | -1.65 | 2.61 |
| Series 4 | -7.06 | 3.77 | -4.74 | 0.19 | -1.71 |

## Step 5: Detect Breaks in Each PC Using KS Test

Split point: **5** (dividing 10 series into two halves)

For each PC, we split the loadings at the median and run a KS test to detect distributional shift.

### KS Test Results
| PC | First Half | Second Half | KS Stat | p-value |
|----|------------|-------------|---------|---------|
| PC1 | [-4.59, 5.77, -7.47, -2.30, -7.06] | [-0.23, 3.55, -3.90, -3.80, 20.04] | 0.600 | 0.357 |
| PC2 | [2.74, -5.09, 3.72, 0.47, 3.77] | [0.22, -9.80, -3.65, 1.47, 6.17] | 0.400 | 0.873 |
| PC3 | [7.16, 1.19, -5.51, 3.16, -4.74] | [3.56, -3.36, 0.31, -0.35, -1.43] | 0.400 | 0.873 |
| PC4 | [5.52, -6.67, -0.68, -1.65, 0.19] | [-2.28, 5.69, -0.60, -0.98, 1.47] | 0.200 | 1.000 |
| PC5 | [-4.25, -5.56, -1.12, 2.61, -1.71] | [4.86, 0.59, 2.38, 1.58, 0.62] | 0.800 | 0.079 |
| PC6 | [-0.09, -0.35, -3.57, -0.89, 3.57] | [-1.67, -1.77, 5.81, -2.00, 0.95] | 0.400 | 0.873 |
| PC7 | [0.79, -0.14, 3.98, -2.17, -3.88] | [0.17, -1.00, 3.52, -1.87, 0.60] | 0.400 | 0.873 |
| PC8 | [-0.26, -0.26, -0.22, 2.00, -2.03] | [-4.18, -0.44, 1.26, 3.69, 0.43] | 0.400 | 0.873 |
| PC9 | [-0.33, -0.20, 1.02, 3.99, 0.05] | [-1.22, 0.23, -0.27, -3.38, 0.09] | 0.400 | 0.873 |

## Step 6: Compute Contagion = |loading| × KS_break_intensity

**Formula**: `contagion_i = sum_k( |loading[i,k]| × KS_stat[k] )`

### Example: Series 0
| PC | Loading | KS Stat | Contribution |
|----|---------|---------|--------------|
| PC1 | -4.5932 | 0.6000 | |-4.5932| × 0.6000 = 2.7559 |
| PC2 | 2.7376 | 0.4000 | |2.7376| × 0.4000 = 1.0950 |
| PC3 | 7.1644 | 0.4000 | |7.1644| × 0.4000 = 2.8658 |
| PC4 | 5.5152 | 0.2000 | |5.5152| × 0.2000 = 1.1030 |
| PC5 | -4.2520 | 0.8000 | |-4.2520| × 0.8000 = 3.4016 |
| PC6 | -0.0925 | 0.4000 | |-0.0925| × 0.4000 = 0.0370 |
| PC7 | 0.7946 | 0.4000 | |0.7946| × 0.4000 = 0.3179 |
| PC8 | -0.2596 | 0.4000 | |-0.2596| × 0.4000 = 0.1038 |
| PC9 | -0.3267 | 0.4000 | |-0.3267| × 0.4000 = 0.1307 |
| **Total** | | | **11.8108** |

### Final Contagion Scores
| Series | Contagion Score |
|--------|-----------------|
| Series 0 | 11.8108 |
| Series 1 | 12.1390 |
| Series 2 | 12.7219 |
| Series 3 | 8.8666 |
| Series 4 | 12.8544 |
| Series 5 | 8.8910 |
| Series 6 | 10.3884 |
| Series 7 | 10.2926 |
| Series 8 | 8.8462 |
| Series 9 | 16.6814 |

## Summary

The PC contagion feature measures how exposed each series is to "market-level" regime shifts detected via KS tests on principal components.

- **High contagion** = Series has high loadings on PCs that show breaks
- **Low contagion** = Series is independent of breaking market modes
