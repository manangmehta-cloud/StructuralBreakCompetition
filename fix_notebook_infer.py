"""
Fix the extract_features import inside the infer function
"""
import json

# Load the notebook
with open('StructuralBreak/submission_final_v2/submission_notebook.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Find the cell with infer function and add the import inside it
for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        source = cell['source']
        for i, line in enumerate(source):
            if 'def infer(X_test: pd.DataFrame, model_directory_path: str)' in line:
                # Find where to insert the import (after the docstring)
                insert_idx = None
                for j in range(i+1, min(i+10, len(source))):
                    if "'''" in source[j] and j > i+1:  # End of docstring
                        insert_idx = j + 1
                        break
                
                if insert_idx:
                    # Insert the import code inside the function
                    import_lines = [
                        "    # Import extract_features from features.py (for CrunchDAO scope)\n",
                        "    import importlib.util\n",
                        "    import os\n",
                        "    try:\n",
                        "        script_dir = os.path.dirname(os.path.abspath(__file__))\n",
                        "    except NameError:\n",
                        "        script_dir = model_directory_path\n",
                        "    features_path = os.path.join(script_dir, 'features.py')\n",
                        "    if not os.path.exists(features_path):\n",
                        "        features_path = os.path.join(model_directory_path, 'features.py')\n",
                        "    if not os.path.exists(features_path):\n",
                        "        features_path = 'features.py'\n",
                        "    spec = importlib.util.spec_from_file_location('local_features', features_path)\n",
                        "    _features_module = importlib.util.module_from_spec(spec)\n",
                        "    spec.loader.exec_module(_features_module)\n",
                        "    extract_features = _features_module.extract_features_with_contagion\n",
                        "    \n"
                    ]
                    
                    # Insert the import lines
                    for idx, import_line in enumerate(import_lines):
                        source.insert(insert_idx + idx, import_line)
                    
                    print(f"Added extract_features import inside infer function at line {insert_idx}")
                    break
        else:
            continue
        break

# Save the fixed notebook
with open('StructuralBreak/submission_final_v2/submission_notebook.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)
print("Notebook saved successfully!")
