"""
Fix the submission_notebook.ipynb to rename the shadowed extract_features function
"""
import json

# Load the notebook
with open('StructuralBreak/submission_final_v2/submission_notebook.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Find the cell with the extract_features definition and rename it
fixed = False
for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        source = cell['source']
        for i, line in enumerate(source):
            if 'def extract_features(df: pd.DataFrame)' in line:
                # Rename the function
                source[i] = line.replace('def extract_features(', 'def _extract_features_unused(')
                # Update docstring  
                if i+1 < len(source) and 'Extract statistical features' in source[i+1]:
                    source[i+1] = "    '''UNUSED - Use imported extract_features instead.'''\n"
                fixed = True
                print(f'Fixed: renamed extract_features to _extract_features_unused')
                break
    if fixed:
        break

if not fixed:
    print('Could not find the extract_features function to rename')
else:
    # Save the fixed notebook
    with open('StructuralBreak/submission_final_v2/submission_notebook.ipynb', 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)
    print('Notebook saved successfully!')
