import torch
from pe_detection import LightweightUNet, evaluate_classification, PEDataset, split_patient_wise
from torch.utils.data import DataLoader

if __name__ == "__main__":
    PROCESSED_DIR = r"d:\FUMPE\processed_data_balanced"
    BATCH_SIZE = 2
    
    # Reload dataset list
    dataset_info = []
    with open(rf"{PROCESSED_DIR}\dataset_info.txt", "r") as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) == 3:
                dataset_info.append((parts[0], parts[1], parts[2]))
                
    _, test_data = split_patient_wise(dataset_info, test_size=0.2)
    test_dataset = PEDataset(test_data, augment=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = LightweightUNet()
    model.load_state_dict(torch.load("pe_unet_model_256.pth", map_location=device, weights_only=True))
    model = model.to(device)
    
    # Output metrics
    evaluate_classification(model, test_loader, device=device)
