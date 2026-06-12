import streamlit as st
import torch
import numpy as np
import cv2
import pydicom
from PIL import Image
from pe_detection import LightweightUNet

st.set_page_config(page_title="AI PE Detection System", layout="wide")

@st.cache_resource
def load_model():
    # Force evaluate mode and map to CPU if no GPU available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = LightweightUNet()
    model.load_state_dict(torch.load("pe_unet_model_256.pth", map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    return model, device

st.title("🫁 Pulmonary Embolism (PE) AI Verification System")
st.markdown("Upload a single medical image to rapidly verify the presence of a Pulmonary Embolism.")

# Initialize model
with st.spinner("Loading Model Engine..."):
    model, device = load_model()

# Fixed System Parameters 
threshold = 0.3
min_pixels_anomaly = 10
st.sidebar.markdown("**Input Compatibility:**")
st.sidebar.markdown("✅ Numpy Array (.npy)\n✅ ")

gt_file = st.sidebar.file_uploader("Ground Truth (.npy)", type=['npy'])

uploaded_file = st.file_uploader("Upload CT Scan File", type=['dcm', 'npy', 'png', 'jpg', 'jpeg'])

if uploaded_file is not None:
    try:
        # 1. Read the Image Content
        if uploaded_file.name.endswith('.npy'):
            img_array = np.load(uploaded_file)
            # Already normalized from our preprocessing pipeline!
        elif uploaded_file.name.endswith('.dcm'):
            dicom = pydicom.dcmread(uploaded_file)
            img_array = dicom.pixel_array.astype(float)
            
            # For a single raw DICOM slice, local min-max scaling is unstable because 
            # it lacks the global 3D volume's boundaries. 
            # Most CT dicoms top out physically around the 12-bit limit (4095) for bone.
            # Normalizing against an absolute static baseline trained on the FUMPE dataset guarantees 
            # uniform intensity and avoids wiping out relative contrast!
            img_array = np.clip(img_array, 0, 4095) / 4095.0
            
        else:
            # Pillow image logic
            img = Image.open(uploaded_file).convert('L') # Convert to Grayscale
            img_array = np.array(img).astype(float)
            
            # For PNG/JPG, the image is already 8-bit [0, 255]. 
            # Dividing by 255 preserves the exact calibrated contrast trained from the volume!
            img_array = img_array / 255.0
            
        # 3. Resize precisely for the UNet model (256x256)
        img_resized = cv2.resize(img_array, (256, 256), interpolation=cv2.INTER_AREA)
        
        # 4. Prepare PyTorch Input Tensor
        input_tensor = torch.tensor(img_resized).unsqueeze(0).unsqueeze(0).float().to(device)
        
        # 5. Extract AI Predictions
        with torch.no_grad():
            raw_output = model(input_tensor)
            pred_mask = (raw_output.squeeze().cpu().numpy() > threshold).astype(np.float32)
            
        pe_pixels = np.sum(pred_mask)
        is_pe = pe_pixels > min_pixels_anomaly
        
        # Load optional Ground Truth Mask
        gt_mask = None
        if gt_file is not None:
            raw_gt = np.load(gt_file)
            gt_mask = cv2.resize(raw_gt, (256, 256), interpolation=cv2.INTER_NEAREST)
            
            # Safeguard: Check if the user accidentally uploaded the raw CT image instead of the mask
            if np.mean(gt_mask) > 0.05 or np.max(gt_mask) > 1.0:
                st.sidebar.error("🚨 **Wrong File Detected in Ground Truth Box!** \n\nYou uploaded a CT image instead of a mask. The entire screen will turn red. Please upload a specific `mask_` file here.")
        
        # 6. Display Diagnostics Headings
        st.markdown("---")
        st.subheader("Diagnostic Status")
        if is_pe:
            st.error(f"🚨 **PULMONARY EMBOLISM DETECTED** (Anomaly Area: {int(pe_pixels)} pixels)")
        else:
            st.success("✅ **NORMAL** (No Pulmonary Embolism detected)")
            
        # 7. Render Visualization Columns
        # If GT is providing, 3 columns. Otherwise, 2 columns.
        cols = st.columns(3 if gt_mask is not None else 2)
        
        with cols[0]:
            st.markdown("##### Original CT")
            display_original = np.clip(img_resized, 0, 1)
            st.image(display_original, use_container_width=True, clamp=True)
            
        with cols[1]:
            st.markdown("##### AI Prediction (Blue)")
            heatmap = np.zeros((*img_resized.shape, 3))
            heatmap[:,:,0] = img_resized
            heatmap[:,:,1] = img_resized
            heatmap[:,:,2] = np.where(pred_mask > 0, np.clip(img_resized + 0.4, 0, 1.0), img_resized)
            st.image(heatmap, use_container_width=True, clamp=True)
            
        if gt_mask is not None:
            with cols[2]:
                st.markdown("##### Ground Truth (Red)")
                gt_heatmap = np.zeros((*img_resized.shape, 3))
                gt_heatmap[:,:,0] = np.where(gt_mask > 0, np.clip(img_resized + 0.4, 0, 1.0), img_resized)
                gt_heatmap[:,:,1] = img_resized
                gt_heatmap[:,:,2] = img_resized
                st.image(gt_heatmap, use_container_width=True, clamp=True)
            
    except Exception as e:
        st.error(f"Error processing the image: {str(e)}")
