import json
import os
from pathlib import Path

def clean_notebook(file_path, keep_section_prefix):
    with open(file_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)

    new_cells = []
    
    # Track if we are in a section 5.x that we want to delete
    # Sections start with "## 5.1", "## 5.2", etc.
    # Section 5 as a whole starts with " 5. MODEL TRAINING & EVALUATION"
    
    in_section_5 = False
    current_sub_section = None # will be "5.1", "5.2", etc.
    
    for cell in nb['cells']:
        source = "".join(cell['source']) if isinstance(cell['source'], list) else cell['source']
        
        # Check if we reached the main Section 5 header
        if cell['cell_type'] == 'markdown' and "5. MODEL TRAINING & EVALUATION" in source:
            in_section_5 = True
            new_cells.append(cell)
            continue
            
        if in_section_5:
            # Check for sub-sections 5.1, 5.2, etc.
            if cell['cell_type'] == 'markdown' and source.strip().startswith("## 5."):
                # Extract the 5.x part
                current_sub_section = source.strip().split()[1] # "5.1", etc.
                
                # Check if we should keep this sub-section
                if keep_section_prefix and current_sub_section.startswith(keep_section_prefix):
                    new_cells.append(cell)
                    keep_this_one = True
                else:
                    keep_this_one = False
                continue
            
            # If we are in a sub-section
            if current_sub_section:
                if keep_this_one:
                    new_cells.append(cell)
                # If we're not keeping, we don't append
                continue
            else:
                # This might be the initialization code (like imports) at start of Section 5
                # We usually keep this unless told otherwise, but let's check if it has imports for other algos
                # The prompt said "delete the cell in algorithm training part which is not belog to specific algorithm"
                # Sub-sections 5.1-5.5 are the training parts.
                new_cells.append(cell)
        else:
            # Outside section 5, keep everything
            new_cells.append(cell)

    nb['cells'] = new_cells
    
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)
    print(f"Cleaned {file_path}")

mapping = {
    'DecisionTree': '5.2',
    'KNN': '5.4',
    'LogisticRegression': '5.1',
    'RandomForest': '5.3',
    'SVM': '5.5',
    'neighbors': '5.4',
    'NaiveBayes': 'NONE' # No 5.x section for NaiveBayes in current template
}

base_dir = r'c:\Users\HP\Documents\ML_ALGORITHMS\Supervised'
for folder in os.listdir(base_dir):
    folder_path = os.path.join(base_dir, folder)
    if os.path.isdir(folder_path):
        nb_path = os.path.join(folder_path, 'Classification_Project.ipynb')
        if os.path.exists(nb_path):
            keep_prefix = mapping.get(folder)
            if keep_prefix:
                clean_notebook(nb_path, None if keep_prefix == 'NONE' else keep_prefix)
            else:
                print(f"No mapping for {folder}, skipping.")
