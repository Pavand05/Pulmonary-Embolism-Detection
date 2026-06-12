import os
import shutil
import numpy as np
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# Setup Paths
INFO_FILE = r'd:\FUMPE\processed_data_balanced\dataset_info.txt'
TEST_DIR = r'd:\FUMPE\Test_Dataset'
TEST_IMAGES_DIR = os.path.join(TEST_DIR, 'images')
TEST_MASKS_DIR = os.path.join(TEST_DIR, 'masks')

os.makedirs(TEST_IMAGES_DIR, exist_ok=True)
os.makedirs(TEST_MASKS_DIR, exist_ok=True)

# 1. Recreate the Exact Mathematical Isolation Split
dataset_info = []
with open(INFO_FILE, "r") as f:
    for line in f:
        parts = line.strip().split(',')
        if len(parts) == 3:
            dataset_info.append(parts)

# Extract just the patient IDs for the Scikit-Learn Splitter
patient_ids = [info[2] for info in dataset_info]
unique_patients = np.unique(patient_ids)

# Split identically to pe_detection.py training setup (Seed 42)
_, test_patients = train_test_split(unique_patients, test_size=0.2, random_state=42)
print("Isolated Test Patients:", test_patients)

# 2. Extract Files
counter = 0
for img_path, mask_path, pat in tqdm(dataset_info, desc="Copying Test Set"):
    if pat in test_patients:
        # We only want to specifically copy test files featuring 
        # actual anomalies (PE count > 0) to make testing easier for the user,
        # but the user might want completely random ones. We'll copy all of them.
        img_basename = os.path.basename(img_path)
        mask_basename = os.path.basename(mask_path)
        
        shutil.copy(img_path, os.path.join(TEST_IMAGES_DIR, f"{pat}_{img_basename}"))
        shutil.copy(mask_path, os.path.join(TEST_MASKS_DIR, f"{pat}_{mask_basename}"))
        counter += 1

print(f"\n[+] Successfully isolated {counter} total Test Set slices into d:\\FUMPE\\Test_Dataset")
