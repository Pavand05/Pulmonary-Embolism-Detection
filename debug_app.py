import torch
import numpy as np
import cv2
from PIL import Image
from pe_detection import LightweightUNet

# Load Model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = LightweightUNet()
model.load_state_dict(torch.load("pe_unet_model_256.pth", map_location=device, weights_only=True))
model.to(device)
model.eval()

# Load png
img = Image.open('sample_pe_test_image.png').convert('L')
img_array = np.array(img).astype(float)
vol_min, vol_max = np.min(img_array), np.max(img_array)
if vol_max > vol_min:
    img_array = (img_array - vol_min) / (vol_max - vol_min)
img_resized = cv2.resize(img_array, (256, 256), interpolation=cv2.INTER_AREA)
input_tensor_png = torch.tensor(img_resized).unsqueeze(0).unsqueeze(0).float().to(device)

print("PNG input shape:", input_tensor_png.shape)
print("PNG input min/max:", input_tensor_png.min().item(), input_tensor_png.max().item())

with torch.no_grad():
    output = model(input_tensor_png)
    pred_mask = (output.squeeze().cpu().numpy() > 0.3).astype(np.float32)
pe_pixels = np.sum(pred_mask)
print("PNG PE pixels:", pe_pixels)

# Now compare with the exact numpy file that the model was evaluated on!
dataset_info = []
with open(r"d:\FUMPE\processed_data_balanced\dataset_info.txt", "r") as f:
    for line in f:
        parts = line.strip().split(',')
        if len(parts) == 3:
            dataset_info.append((parts[0], parts[1], parts[2]))

# find same png
for img_path, mask_path, pat in dataset_info:
    mask = np.load(mask_path)
    if np.sum(mask) > 10:
        img_np = np.load(img_path)
        img_np_tensor = torch.tensor(img_np).unsqueeze(0).unsqueeze(0).float().to(device)
        print("\nNPY input shape:", img_np_tensor.shape)
        print("NPY input min/max:", img_np_tensor.min().item(), img_np_tensor.max().item())
        
        with torch.no_grad():
            output_npy = model(img_np_tensor)
            pred_mask_npy = (output_npy.squeeze().cpu().numpy() > 0.3).astype(np.float32)
        pe_pixels_npy = np.sum(pred_mask_npy)
        print("NPY PE pixels:", pe_pixels_npy)
        break
