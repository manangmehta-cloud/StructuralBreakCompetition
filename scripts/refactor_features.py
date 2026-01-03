import os

file_path = 'submission_final_v2/features.py'
with open(file_path, 'r') as f:
    lines = f.readlines()

# Locate the inner function
start_idx = -1
end_idx = -1
extract_def_idx = -1

for i, line in enumerate(lines):
    if line.startswith('def extract_features('):
        extract_def_idx = i
    
    # Identify the inner function definition (indented)
    if 'def calc_all_features(group):' in line and line.strip() == 'def calc_all_features(group):':
         start_idx = i
    
    # Identify where the parallel block starts (I added this previously)
    if 'from joblib import Parallel' in line and start_idx != -1 and end_idx == -1:
         end_idx = i

# Adjustment: end_idx should capture the empty lines before the import
# In the file, it looks like:
# 1070:         return pd.Series(res)
# 1071: 
# 1072:     # Apply calculation (Parallelized)
# 1073:     from joblib import Parallel...

# So end_idx as found above points to "from joblib...".
# We want to remove the lines *before* it up to start_idx.
# But wait, there is a comment "# Apply calculation (Parallelized)" at line 1072.
# My script looks for 'from joblib'.
# So I should backtrack to find the end of the function.
# The function ends with dedent.

# Let's verify end_idx
if start_idx == -1 or extract_def_idx == -1:
    print(f"Error: Could not find markers. Start: {start_idx}, Extract: {extract_def_idx}")
    exit(1)

# Refine end_idx: look for the start of the parallel block explicitly
# The lines I added were:
#     # Apply calculation (Parallelized)
#     from joblib import Parallel, delayed
for i in range(start_idx, len(lines)):
    if 'from joblib import Parallel' in lines[i]:
        # found the import. The check implies we delete up to here?
        # Include the comment above it?
        if 'Apply calculation' in lines[i-1]:
             end_idx = i - 1
        else:
             end_idx = i
        break

if end_idx == -1:
    print("Error: Could not find end of function")
    exit(1)

print(f"Moving lines {start_idx} to {end_idx}")

# Extract function text
func_lines = lines[start_idx:end_idx]

# Dedent
dedented = []
for line in func_lines:
    if line.startswith('    '):
        dedented.append(line[4:])
    elif line.strip() == '':
        dedented.append(line)
    else:
        # This shouldn't happen for valid indented code, but maybe comments?
        # line 719 was empty.
        dedented.append(line)

# Create new content
# 1. Everything up to extract_features
# 2. The dedented function
# 3. extract_features definition to start_idx
# 4. The rest (skipping the inner function)
new_lines = lines[:extract_def_idx] + dedented + ['\n\n'] + lines[extract_def_idx:start_idx] + lines[end_idx:]

# Switch backend from threading to loky
final_content = "".join(new_lines).replace("backend='threading'", "backend='loky'")

with open(file_path, 'w') as f:
    f.write(final_content)

print("Refactor complete.")
