"""
Package Submission for CrunchDAO

Creates submission_final.zip containing:
- submission_notebook.ipynb (the main submission)
- All model files (lgb, xgb, cb models)
- features.py
- requirements.txt
"""
import shutil
import os
import zipfile

def package_submission():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    submission_dir = os.path.join(base_dir, 'submission')
    notebook_path = os.path.join(base_dir, 'submission_notebook.ipynb')
    output_zip = os.path.join(base_dir, 'submission_final.zip')
    
    # Files to include
    required_files = [
        # 3-GBDT Ensemble models
        'lgb_models.joblib',
        'xgb_models.joblib', 
        'cb_models.joblib',
        'gbdt_best_params.joblib',
        # GRU models (5-fold)
        'dl_fold_0.pth',
        'dl_fold_1.pth',
        'dl_fold_2.pth',
        'dl_fold_3.pth',
        'dl_fold_4.pth',
        # Core files
        'features.py',
        'infer.py',
        '__init__.py',
        # Ensemble weights
        'ensemble_weights.joblib',
    ]
    
    # Optional files (include if present)
    optional_files = [
        'model.joblib',
        'scaler.joblib',
        'pca.joblib',
        'requirements.txt',
        'infer.py',
    ]
    
    print(f"Creating submission_final.zip...")
    print(f"  Submission dir: {submission_dir}")
    print(f"  Notebook: {notebook_path}")
    
    with zipfile.ZipFile(output_zip, 'w', zipfile.ZIP_DEFLATED) as zf:
        # Add notebook
        if os.path.exists(notebook_path):
            zf.write(notebook_path, 'submission_notebook.ipynb')
            print(f"  Added: submission_notebook.ipynb")
        else:
            print(f"  WARNING: notebook not found at {notebook_path}")
        
        # Add required files from submission dir
        for fname in required_files:
            fpath = os.path.join(submission_dir, fname)
            if os.path.exists(fpath):
                zf.write(fpath, fname)
                size_mb = os.path.getsize(fpath) / (1024 * 1024)
                print(f"  Added: {fname} ({size_mb:.1f} MB)")
            else:
                print(f"  MISSING: {fname}")
        
        # Add optional files
        for fname in optional_files:
            fpath = os.path.join(submission_dir, fname)
            if os.path.exists(fpath):
                zf.write(fpath, fname)
                size_kb = os.path.getsize(fpath) / 1024
                print(f"  Added: {fname} ({size_kb:.1f} KB)")
    
    final_size_mb = os.path.getsize(output_zip) / (1024 * 1024)
    print(f"\nDone!")
    print(f"Updated package: {output_zip} ({final_size_mb:.1f} MB)")

if __name__ == "__main__":
    package_submission()
