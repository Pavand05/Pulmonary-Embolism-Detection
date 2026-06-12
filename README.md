# 🫁 Pulmonary Embolism (PE) Detection System

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An AI-powered clinical decision support system designed to automatically detect and segment pulmonary embolisms in 2D CT Pulmonary Angiography (CTPA) slices. Powered by a highly optimized, parameter-reduced **Lightweight U-Net** architecture, the system is designed to run efficiently on low-resource hardware (such as 4GB VRAM consumer-grade GPUs) while maintaining high sensitivity.

---

## 🌟 Key Features

* **Resource-Efficient Architecture**: Halved channel dimensions across the U-Net layers to fit comfortably within 4GB VRAM limits (e.g., NVIDIA RTX 3050), facilitating local deployment.
* **Sensitivity-First Loss Engine**: Utilizes a hybrid **Weighted Binary Cross-Entropy (BCE) + Dice Loss** with a false-negative scaling factor (`pos_weight = 5.0`) to penalize missed emboli 5x, achieving a high diagnostic recall of **91.06%**.
* **Leak-Free Data Preprocessing**: Implements a strict patient-wise 80/20 data split (avoiding slice-wise leakage) combined with global Hounsfield Unit (HU) normalization and 1:1 active class balancing to resolve majority-class bias.
* **Streamlit Web Dashboard**: Interactive user interface allowing clinicians to upload DICOM (`.dcm`), numpy (`.npy`), or standard image slices to overlay real-time AI probability heatmaps (with a sigmoid threshold $>0.3$).

---

## 📈 Performance Summary (Test Set)

| Metric | Score | Detail / Focus |
|---|---|---|
| **Recall (Sensitivity)** | **`91.06%`** | Maximizes detection rate to prevent dangerous false negatives |
| **F1 Score** | **`84.65%`** | Balances spatial overlap and classification correctness |
| **Accuracy** | **`83.49%`** | Overall pixel-level classification accuracy |
| **Precision** | **`79.08%`** | Controls rate of false alarms on healthy tissues |
| **Dice Loss** | **`0.1990`** | Regional segment overlap loss |

---

## 📂 Project Structure

```bash
├── app.py                      # Main Streamlit web application interface
├── pe_detection.py             # Lightweight U-Net model and training definitions
├── evaluate_metrics.py         # Pipeline validation and metrics calculator
├── extract_test_set.py         # Test split isolation utility
├── generate_formulas.py        # LaTeX mathematical formula asset generator
├── requirements.txt            # System dependencies manifest
├── .gitignore                  # Git tracking exclusions
└── README.md                   # Project documentation
```

> [!NOTE]
> Medical image datasets (`CT_scans/`, `GroundTruth/`, `processed_data_balanced/`) and the model weights file (`pe_unet_model_256.pth`, ~31MB) are ignored by Git to prevent repository bloat.

---

## ⚙️ Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/<YOUR-USERNAME>/<YOUR-REPO-NAME>.git
cd FUMPE
```

### 2. Set Up Virtual Environment (Recommended)
```bash
python -m venv venv
# On Windows
venv\Scripts\activate
# On Linux/macOS
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Add Model Weights
Ensure your pre-trained model weights (`pe_unet_model_256.pth`) are placed in the root directory of this project:
```bash
# Verify the weights file exists in the folder
pe_unet_model_256.pth
```

---

## 🚀 Running the Streamlit App

Launch the local web server to interact with the model:
```bash
streamlit run app.py
```
By default, the web interface will be accessible at `http://localhost:8501`.

### App Usage:
1. **Upload File**: Upload a single CT slice. Supported formats:
   * **DICOM (`.dcm`)**: Automatically normalized against standard CT intensity boundaries (clipped at `[0, 4095]` and normalized).
   * **Numpy (`.npy`)**: Processed slices from the training/test caches.
   * **Image (`.png`, `.jpg`, `.jpeg`)**: Standard 8-bit slices (normalized `/ 255.0`).
2. **Ground Truth Verification (Optional)**: Upload the corresponding ground truth `.npy` mask via the sidebar to display an overlay for comparison.
3. **Analyze**: The app will classify the scan as `🚨 PULMONARY EMBOLISM DETECTED` or `✅ NORMAL` (thresholded at $>0.3$ probability and anomaly area $>10$ pixels) and display original and prediction heatmaps.

---

## 📧 License
This project is licensed under the MIT License - see the LICENSE file for details.
