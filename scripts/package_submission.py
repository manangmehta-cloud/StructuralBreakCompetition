import os
import shutil
import glob
from zipfile import ZipFile
import sys

# Import the notebook generator
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from generate_meta_notebook import create_meta_learner_notebook
import nbformat as nbf

def package_submission():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    source_dir = os.path.join(base_dir, 'submission')
    target_dir = os.path.join(base_dir, 'submission_meta')
    
    if not os.path.exists(target_dir):
        os.makedirs(target_dir)
        print(f"Created {target_dir}")
        
    print("Copying files...")
    
    # 1. Copy features.py
    shutil.copy2(os.path.join(source_dir, 'features.py'), os.path.join(target_dir, 'features.py'))
    
    # 2. Copy models (*.joblib, *.pth)
    for ext in ['*.joblib', '*.pth']:
        for file in glob.glob(os.path.join(source_dir, ext)):
            shutil.copy2(file, target_dir)
            print(f"  Copied {os.path.basename(file)}")
            
    # 3. Generate Notebook
    print("Generating notebook...")
    nb = create_meta_learner_notebook()
    nb_path = os.path.join(target_dir, 'submission_notebook.ipynb')
    with open(nb_path, 'w') as f:
        nbf.write(nb, f)
    print(f"  Saved {nb_path}")
    
    # 4. Create requirements.txt
    req_path = os.path.join(target_dir, 'requirements.txt')
    with open(req_path, 'w') as f:
        f.write("catboost==1.2\nlightgbm==4.1.0\nscikit-learn==1.3.2\npandas==2.1.4\njoblib==1.3.2\n")
    print(f"  Saved {req_path}")
    
    # 5. Zip it up
    zip_path = os.path.join(base_dir, 'submission_meta.zip')
    print(f"Zipping to {zip_path}...")
    with ZipFile(zip_path, 'w') as zipf:
        # Walk target_dir and add all files
        for root, _, files in os.walk(target_dir):
            for file in files:
                abs_path = os.path.join(root, file)
                rel_path = os.path.relpath(abs_path, target_dir)
                zipf.write(abs_path, rel_path)
                
    print("Done!")

if __name__ == "__main__":
    package_submission()
