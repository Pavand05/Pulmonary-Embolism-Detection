import numpy as np
import cv2

dataset_info = []
with open(r"d:\FUMPE\processed_data_balanced\dataset_info.txt", "r") as f:
    for line in f:
        parts = line.strip().split(',')
        if len(parts) == 3:
            dataset_info.append((parts[0], parts[1], parts[2]))

# Find a slice with PE
for img_path, mask_path, pat in dataset_info:
    mask = np.load(mask_path)
    if np.sum(mask) > 10:
        img = np.load(img_path)
        # Denormalize
        img_denorm = (img * 255).astype(np.uint8)
        cv2.imwrite(r"d:\FUMPE\sample_pe_test_image.png", img_denorm)
        print("Saved sample_pe_test_image.png")
        break
