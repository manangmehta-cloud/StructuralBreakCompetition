"""
Generate GBDT-only Submission Notebook (minimal version)
Uses features.py via importlib - no inline feature code to avoid conflicts.
"""
import nbformat as nbf

def create_notebook():
    nb = nbf.v4.new_notebook()
    
    # Cell 1: Header
    nb.cells.append(nbf.v4.new_markdown_cell("""# Structural Break Detection - GBDT Ensemble

**Model:** 10-fold bagged LightGBM + XGBoost + CatBoost  
**Features:** 178 (EVT, quantile regression, copula, PC contagion)  
**OOF AUC:** 0.7497
"""))

    # Cell 2: Setup with importlib loading of features.py
    setup_code = '''import os
import sys
import typing
import joblib
import numpy as np
import pandas as pd
import importlib.util

# Load features.py from same directory using importlib (avoids CrunchDAO package conflict)
def _load_features_module():
    # Get directory containing this notebook/script
    try:
        script_dir = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        script_dir = os.getcwd()
    
    features_path = os.path.join(script_dir, 'features.py')
    if not os.path.exists(features_path):
        features_path = 'features.py'
    
    print(f"Loading features from: {features_path}")
    spec = importlib.util.spec_from_file_location("local_features", features_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

_features_module = _load_features_module()
extract_features = _features_module.extract_features_with_contagion

print(f"Features module loaded - using extract_features_with_contagion")
print(f"Pandas: {pd.__version__}")
'''
    nb.cells.append(nbf.v4.new_code_cell(setup_code))

    # Cell 3: Load Data
    load_code = '''import crunch
crunch_tools = crunch.load_notebook()

print("Loading data...")
X_train, y_train, X_test = crunch_tools.load_data()

X_train = typing.cast(pd.DataFrame, X_train)
y_train = typing.cast(pd.Series, y_train)
X_test = typing.cast(pd.DataFrame, X_test)
print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
'''
    nb.cells.append(nbf.v4.new_code_cell(load_code))

    # Cell 4: Train function
    train_code = '''def train(X_train: pd.DataFrame, y_train: pd.DataFrame, model_directory_path: str):
    """Models are pre-trained locally with 10-fold CV and Optuna tuning."""
    print("Models are pre-trained locally - nothing to train.")
    return None
'''
    nb.cells.append(nbf.v4.new_code_cell(train_code))

    # Cell 5: Infer function (GBDT only, loads features.py internally)
    infer_code = '''def infer(X_test: pd.DataFrame, model_directory_path: str) -> pd.DataFrame:
    """GBDT Ensemble Inference (LightGBM + XGBoost + CatBoost)"""
    import importlib.util
    
    # Load features.py from model directory
    def _load_features():
        features_path = os.path.join(model_directory_path, 'features.py')
        if not os.path.exists(features_path):
            features_path = 'features.py'
        print(f"Loading features from: {features_path}")
        spec = importlib.util.spec_from_file_location("local_features", features_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.extract_features_with_contagion
    
    extract_features = _load_features()
    
    # Extract features using the loaded function (178 features)
    print("Extracting features...")
    features = extract_features(X_test)
    X_feat = features.fillna(0).replace([np.inf, -np.inf], 0)
    print(f"  Generated {X_feat.shape[1]} features")
    
    # Helper to find model files
    def get_path(fname):
        p1 = os.path.join(model_directory_path, fname)
        p2 = os.path.join(model_directory_path, 'model', fname)
        if os.path.exists(p1): return p1
        if os.path.exists(p2): return p2
        return None
    
    # GBDT Ensemble Predictions
    gbdt_preds = []
    
    # LightGBM
    lgb_path = get_path('lgb_models.joblib')
    if lgb_path:
        lgb_models = joblib.load(lgb_path)
        for model in lgb_models:
            gbdt_preds.append(model.predict_proba(X_feat)[:, 1])
        print(f"  LightGBM: {len(lgb_models)} fold models")
    
    # XGBoost
    xgb_path = get_path('xgb_models.joblib')
    if xgb_path:
        xgb_models = joblib.load(xgb_path)
        for model in xgb_models:
            gbdt_preds.append(model.predict_proba(X_feat)[:, 1])
        print(f"  XGBoost: {len(xgb_models)} fold models")
    
    # CatBoost
    cb_path = get_path('cb_models.joblib')
    if cb_path:
        cb_models = joblib.load(cb_path)
        for model in cb_models:
            gbdt_preds.append(model.predict_proba(X_feat)[:, 1])
        print(f"  CatBoost: {len(cb_models)} fold models")
    
    # Average all models
    if gbdt_preds:
        final_preds = np.mean(gbdt_preds, axis=0)
        print(f"  TOTAL: {len(gbdt_preds)} models averaged")
    else:
        print("WARNING: No GBDT models found!")
        final_preds = np.full(len(X_feat), 0.5)
    
    prediction = pd.Series(final_preds, index=features.index, name='structural_breakpoint')
    return prediction
'''
    nb.cells.append(nbf.v4.new_code_cell(infer_code))

    # Cell 6: Submit
    submit_code = '''crunch_tools.submit(
    train=train,
    infer=infer
)
'''
    nb.cells.append(nbf.v4.new_code_cell(submit_code))

    return nb


if __name__ == "__main__":
    nb = create_notebook()
    
    # Save to submission_gbdt folder
    with open('submission_gbdt/submission_notebook.ipynb', 'w') as f:
        nbf.write(nb, f)
    
    print("Notebook created: submission_gbdt/submission_notebook.ipynb")
