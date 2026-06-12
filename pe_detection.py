import os
import glob
import random
import numpy as np
import scipy.io
import pydicom
import cv2
import matplotlib.pyplot as plt
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import torchvision.transforms.functional as TF

# Make results reproducible
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

# ==========================================
# 1. Data Loading and Preprocessing
# ==========================================

def load_dicom_volume(patient_folder):
    """
    Reads DICOM files for a patient, sorts them by slice position,
    and stacks them into a 3D numpy array.
    """
    dicom_files = [os.path.join(patient_folder, f) for f in os.listdir(patient_folder) if f.endswith('.dcm') or not f.startswith('.')]
    slices = [pydicom.dcmread(f) for f in dicom_files if os.path.isfile(f)]
    
    # Sort slices by Instance Number to ensure correct Z-axis ordering
    try:
        slices.sort(key=lambda x: int(x.InstanceNumber))
    except Exception:
        slices.sort(key=lambda x: float(x.ImagePositionPatient[2]))
        
    # Stack slices to form 3D volume
    volume = np.stack([s.pixel_array for s in slices], axis=-1).astype(np.float32)
    return volume

def load_mat_mask(mat_file):
    """
    Loads MATLAB .mat file and extracts the 'Mask' key.
    """
    mat = scipy.io.loadmat(mat_file)
    mask = mat['Mask']
    return mask

def preprocess_ct(volume):
    """
    Normalizes a 3D CT volume to the range [0, 1].
    """
    vol_min, vol_max = np.min(volume), np.max(volume)
    if vol_max > vol_min:
        volume = (volume - vol_min) / (vol_max - vol_min)
    return volume

def prepare_data_on_disk(ct_dir, mask_dir, output_dir, target_size=(256, 256)):
    """
    Loads all patients, extracts 2D slices, resizes them, filters them, 
    and saves them to disk to prevent out-of-memory errors on 4GB VRAM GPUs.
    Creates a new target processed_data folder specifically for the 256 shape.
    """
    patients = sorted([p for p in os.listdir(ct_dir) if p.startswith('PAT')])
    
    os.makedirs(output_dir, exist_ok=True)
    images_dir = os.path.join(output_dir, 'images')
    masks_dir = os.path.join(output_dir, 'masks')
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(masks_dir, exist_ok=True)
    
    info_file = os.path.join(output_dir, 'dataset_info.txt')
    
    # If already proccessed, skip extraction
    if os.path.exists(info_file):
        print("Found existing processed data. Loading paths instead of re-extracting...")
        dataset_info = []
        with open(info_file, 'r') as f:
            for line in f:
                parts = line.strip().split(',')
                if len(parts) == 3:
                    dataset_info.append((parts[0], parts[1], parts[2]))
        return dataset_info
        
    dataset_info = []
    idx = 0
    
    for pat in tqdm(patients, desc="Extracting, Resizing (256x256) & Saving Slices"):
        pat_dir = os.path.join(ct_dir, pat)
        mat_file = os.path.join(mask_dir, f"{pat}.mat")
        
        if not os.path.isdir(pat_dir) or not os.path.exists(mat_file):
            continue
            
        vol = load_dicom_volume(pat_dir)
        mask = load_mat_mask(mat_file)
        
        min_z = min(vol.shape[2], mask.shape[2])
        vol = vol[:, :, :min_z]
        mask = mask[:, :, :min_z]
            
        vol = preprocess_ct(vol)
        mask = mask.astype(np.float32)
        
        pe_slices = []
        non_pe_slices = []
        
        num_slices = vol.shape[2]
        for i in range(num_slices):
            slice_ct = vol[:, :, i]
            slice_mask = mask[:, :, i]
            
            # Filter criterion
            if np.sum(slice_mask) > 0:
                pe_slices.append((slice_ct, slice_mask))
            else:
                non_pe_slices.append((slice_ct, slice_mask))
                
        # Balance dataset per patient (1:1 ratio to prevent class imbalance)
        num_non_pe = min(len(non_pe_slices), len(pe_slices))
        if len(pe_slices) == 0 and len(non_pe_slices) > 0:
            num_non_pe = min(len(non_pe_slices), 10)
            
        sampled_non_pe = random.sample(non_pe_slices, num_non_pe)
        
        for img, msk in pe_slices + sampled_non_pe:
            # Resize constraints for 4GB VRAM requirements
            img_resized = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
            msk_resized = cv2.resize(msk, target_size, interpolation=cv2.INTER_NEAREST)
            
            # Ensure mask is strictly binary [0, 1] after nearest neighbor resize
            msk_resized = (msk_resized > 0).astype(np.float32)
            
            img_path = os.path.join(images_dir, f"img_{idx}.npy")
            msk_path = os.path.join(masks_dir, f"mask_{idx}.npy")
            
            np.save(img_path, img_resized)
            np.save(msk_path, msk_resized)
            
            dataset_info.append((img_path, msk_path, pat))
            idx += 1
            
    with open(info_file, 'w') as f:
        for item in dataset_info:
            f.write(f"{item[0]},{item[1]},{item[2]}\n")
            
    return dataset_info

# ==========================================
# 2. PyTorch Dataset & Splitting
# ==========================================

class PEDataset(Dataset):
    """
    Custom PyTorch Dataset for Pulmonary Embolism.
    Loads slices from disk on-the-fly to prevent Out-of-Memory (OOM) errors.
    """
    def __init__(self, data_list, augment=False):
        self.data_list = data_list
        self.augment = augment

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        img_path, mask_path, _ = self.data_list[idx]
        
        # Load from disk
        img = np.load(img_path)
        mask = np.load(mask_path)
        
        # Convert to Tensors: (C, H, W)
        img_tensor = torch.tensor(img).unsqueeze(0).float()   # (1, 256, 256)
        mask_tensor = torch.tensor(mask).unsqueeze(0).float() # (1, 256, 256)
        
        # Data Augmentation (Bonus)
        if self.augment:
            if random.random() > 0.5:
                img_tensor = TF.hflip(img_tensor)
                mask_tensor = TF.hflip(mask_tensor)
            if random.random() > 0.5:
                img_tensor = TF.vflip(img_tensor)
                mask_tensor = TF.vflip(mask_tensor)
                
            angle = random.uniform(-15, 15)
            img_tensor = TF.rotate(img_tensor, angle)
            mask_tensor = TF.rotate(mask_tensor, angle)
            
        return img_tensor, mask_tensor

def split_patient_wise(data_info, test_size=0.2):
    """
    Splits data by patient to ensure no slices from the same patient are in both train and test.
    """
    patient_ids = [info[2] for info in data_info]
    unique_patients = np.unique(patient_ids)
    train_patients, test_patients = train_test_split(unique_patients, test_size=test_size, random_state=SEED)
    
    train_data = [info for info in data_info if info[2] in train_patients]
    test_data = [info for info in data_info if info[2] in test_patients]
    
    return train_data, test_data


# ==========================================
# 3. Model Architecture: Lightweight U-Net
# ==========================================

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)

class LightweightUNet(nn.Module):
    """
    Lightweight U-Net architecture built for 4GB VRAM constraint constraints.
    Input: (B, 1, 256, 256) -> Output: (B, 1, 256, 256)
    Feature map depth reduced by a factor of 2.
    """
    def __init__(self):
        super().__init__()
        
        # Encoder (Reduced size for 4GB GPU compatibility)
        self.down1 = DoubleConv(1, 32)
        self.pool1 = nn.MaxPool2d(2)
        self.down2 = DoubleConv(32, 64)
        self.pool2 = nn.MaxPool2d(2)
        self.down3 = DoubleConv(64, 128)
        self.pool3 = nn.MaxPool2d(2)
        self.down4 = DoubleConv(128, 256)
        self.pool4 = nn.MaxPool2d(2)
        
        # Bottleneck
        self.bottleneck = DoubleConv(256, 512)
        
        # Decoder
        self.up1 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.conv1 = DoubleConv(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.conv2 = DoubleConv(256, 128)
        self.up3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.conv3 = DoubleConv(128, 64)
        self.up4 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.conv4 = DoubleConv(64, 32)
        
        self.out_conv = nn.Conv2d(32, 1, 1)
        
    def forward(self, x):
        d1 = self.down1(x)
        p1 = self.pool1(d1)
        d2 = self.down2(p1)
        p2 = self.pool2(d2)
        d3 = self.down3(p2)
        p3 = self.pool3(d3)
        d4 = self.down4(p3)
        p4 = self.pool4(d4)
        
        bn = self.bottleneck(p4)
        
        u1 = self.up1(bn)
        u1 = torch.cat([u1, d4], dim=1)
        c1 = self.conv1(u1)
        
        u2 = self.up2(c1)
        u2 = torch.cat([u2, d3], dim=1)
        c2 = self.conv2(u2)
        
        u3 = self.up3(c2)
        u3 = torch.cat([u3, d2], dim=1)
        c3 = self.conv3(u3)
        
        u4 = self.up4(c3)
        u4 = torch.cat([u4, d1], dim=1)
        c4 = self.conv4(u4)
        
        out = self.out_conv(c4)
        return torch.sigmoid(out)

# ==========================================
# 4. Training Loop & Losses
# ==========================================

def dice_loss(pred, target, smooth=1e-5):
    """
    Computes a stronger batch-wise Dice Loss signal for segmentation.
    """
    intersection = (pred * target).sum()
    dice_val = 1 - ((2. * intersection + smooth) / (pred.sum() + target.sum() + smooth))
    return dice_val

def bce_dice_loss(pred, target, pos_weight=1.0):
    bce = nn.BCELoss(reduction='none')(pred, target)
    if pos_weight != 1.0:
        weight_mask = target * pos_weight + (1 - target)
        bce = (bce * weight_mask).mean()
    else:
        bce = bce.mean()
        
    dice = dice_loss(pred, target)
    return 0.5 * bce + 0.5 * dice

def train_model(model, train_loader, val_loader, num_epochs=5, device='cuda', lr=1e-4):
    """
    Trains the Lightweight U-Net model with BCE + Dice loss.
    Contains CUDA OOM graceful handling (empties cache automatically).
    Includes Best Checkpoint Tracking (Early Stopping).
    """
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    best_val_loss = float('inf')
    best_model_weights = None
    
    print("\nStarting Training...")
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]")
        for images, masks in loop:
            try:
                images, masks = images.to(device), masks.to(device)
                
                optimizer.zero_grad()
                outputs = model(images)
                
                # Positive Weighting parameter safely integrated into the Loss Function
                loss = bce_dice_loss(outputs, masks, pos_weight=5.0)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                loop.set_postfix(loss=loss.item())
            except RuntimeError as e:
                # Graceful CUDA OOM recovery fallback
                if 'out of memory' in str(e):
                    print(f"\n[!] CUDA Out of Memory Exception caught. Emptying network cache...")
                    torch.cuda.empty_cache()
                    continue
                else:
                    raise e
            
        train_loss /= len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, masks in val_loader:
                try:
                    images, masks = images.to(device), masks.to(device)
                    outputs = model(images)
                    loss = bce_dice_loss(outputs, masks)
                    val_loss += loss.item()
                except RuntimeError as e:
                    if 'out of memory' in str(e):
                        torch.cuda.empty_cache()
                        continue
                    else:
                        raise e
                        
        val_loss /= len(val_loader)
        
        print(f"Epoch [{epoch+1}/{num_epochs}] - Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        
        # Checkpointing functionality for Best Epoch
        if val_loss < best_val_loss:
            print(f"  -> Validation Loss Improved! ({best_val_loss:.4f} -> {val_loss:.4f}). Saving checkpoint.")
            best_val_loss = val_loss
            # Create a deep copy of the model weights on CPU to save memory
            best_model_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        
    # Reload the Best Weights before handing back the model
    if best_model_weights is not None:
        model.load_state_dict(best_model_weights)
        print(f"\nTraining Routine Complete. Reloaded Best Weights (Validation Loss: {best_val_loss:.4f})")
        
    return model

# ==========================================
# 5. Evaluation and Verification
# ==========================================

def evaluate_classification(model, loader, device, threshold=0.3, mask_sum_threshold=10):
    """
    Converts segmentation to PE vs Non-PE classification and computes metrics.
    If generated mask volume (sum > mask_sum_threshold), predict PE.
    Note: Threshold lowered slightly for 256x256 resolution.
    """
    model.eval()
    all_preds = []
    all_targets = []
    total_dice = 0.0
    
    print("\nEvaluating model. Computing metrics...")
    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks_cpu = masks.numpy()
            
            outputs = model(images)
            
            # Dice calculation
            total_dice += (1 - dice_loss(outputs.cpu(), masks)).item() * images.size(0)
            
            outputs_thresh = (outputs > threshold).float().cpu().numpy()
            
            for i in range(len(outputs_thresh)):
                pred_pe = 1 if np.sum(outputs_thresh[i]) > mask_sum_threshold else 0
                true_pe = 1 if np.sum(masks_cpu[i]) > 0 else 0
                all_preds.append(pred_pe)
                all_targets.append(true_pe)
                
    acc = accuracy_score(all_targets, all_preds)
    prec = precision_score(all_targets, all_preds, zero_division=0)
    rec = recall_score(all_targets, all_preds, zero_division=0)
    f1 = f1_score(all_targets, all_preds, zero_division=0)
    avg_dice = total_dice / len(loader.dataset)
    
    print("\nSegmentation Metrics:")
    print(f"Average Dice Coefficient: {avg_dice:.4f}")
    
    print("\nClassification Metrics:")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1 Score : {f1:.4f}")
    
    return acc, prec, rec, f1, avg_dice

# ==========================================
# 6. Visualization 
# ==========================================

def visualize_predictions(model, dataset, num_samples=3, device='cuda'):
    """
    Plots original CT, Ground Truth Mask, and Predicted Overlay.
    """
    model.eval()
    model = model.to(device)
    
    indices = random.sample(range(len(dataset)), num_samples)
    
    fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4 * num_samples))
    if num_samples == 1: axes = [axes]
    
    for i, idx in enumerate(indices):
        img_tensor, mask_tensor = dataset[idx]
        img_input = img_tensor.unsqueeze(0).to(device)
        
        with torch.no_grad():
            pred_mask = model(img_input).squeeze().cpu().numpy() > 0.3
            
        img_np = img_tensor.squeeze().numpy()
        mask_np = mask_tensor.squeeze().numpy()
        
        axes[i][0].imshow(img_np, cmap='gray')
        axes[i][0].set_title("Input CT (256x256)")
        axes[i][0].axis('off')
        
        axes[i][1].imshow(img_np, cmap='gray')
        axes[i][1].imshow(mask_np, cmap='Reds', alpha=0.5)
        axes[i][1].set_title("Ground Truth Mask")
        axes[i][1].axis('off')
        
        axes[i][2].imshow(img_np, cmap='gray')
        axes[i][2].imshow(pred_mask, cmap='Blues', alpha=0.5)
        axes[i][2].set_title("Predicted Overlay")
        axes[i][2].axis('off')

    plt.tight_layout()
    plt.savefig('pe_predictions_overlay.png')
    print("Saved sample predictions to pe_predictions_overlay.png")
    
    plt.close()


# ==========================================
# Main Execution Flow
# ==========================================

if __name__ == "__main__":
    # Define paths according to project structure
    CT_DIR = r"d:\FUMPE\CT_scans"
    MASK_DIR = r"d:\FUMPE\GroundTruth"
    
    # Create a new directory for strictly balanced arrays to force re-extraction
    PROCESSED_DIR = r"d:\FUMPE\processed_data_balanced"
    
    # 1. Load Data
    print("--- 1. Data Processing to Disk (OOM Prevention & 256x256 Resize) ---")
    dataset_info = prepare_data_on_disk(CT_DIR, MASK_DIR, PROCESSED_DIR, target_size=(256, 256))
    
    if len(dataset_info) == 0:
        print("No paired CT slices and masks were loaded. Check paths and dataset structure.")
        exit(1)
        
    patient_ids_loaded = [info[2] for info in dataset_info]
    print(f"Total slices extracted: {len(dataset_info)} from {len(np.unique(patient_ids_loaded))} patients.")
    
    # 2. Split Dataset Patient-wise
    print("\n--- 2. Dataset Splitting Patient-wise ---")
    train_data, test_data = split_patient_wise(dataset_info, test_size=0.2)
    print(f"Train slices: {len(train_data)} | Test slices: {len(test_data)}")
    
    train_dataset = PEDataset(train_data, augment=True)
    test_dataset = PEDataset(test_data, augment=False)
    
    # Set optimized DataLoaders for 4GB VRAM GPU Constraints
    BATCH_SIZE = 2 # Mandatory batch size 2 for 4GB RTX 3050 limitations
    NUM_WORKERS = 4 
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, 
                              num_workers=NUM_WORKERS, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, 
                             num_workers=NUM_WORKERS, pin_memory=True)
    
    # Setup Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Optimize GPU Convolutional algorithms dynamically for fixed shapes
    if device.type == 'cuda':
        torch.cuda.empty_cache() # Clear cache before starting
        torch.backends.cudnn.benchmark = True
    
    # 3 & 4. Initialize and Train Model
    print("\n--- 3. Training Lightweight U-Net Model ---")
    model = LightweightUNet()
    
    # Small but important stability enhancement
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight)
    
    EPOCHS = 12
    trained_model = train_model(model, train_loader, test_loader, num_epochs=EPOCHS, device=device)
    
    # Save the trained weights
    torch.save(trained_model.state_dict(), "pe_unet_model_256.pth")
    print("Model weights saved to pe_unet_model_256.pth")
    
    # 5. Evaluate Classification & Dice Metrics
    print("\n--- 4. Evaluating Classification ---")
    evaluate_classification(trained_model, test_loader, device=device)
    
    # 6. Visualizations
    print("\n--- 5. Generating Visualizations ---")
    visualize_predictions(trained_model, test_dataset, num_samples=3, device=device)
    
    print("\n[+] End-to-end pipeline execution complete. Fully optimized for 4GB VRAM.")
