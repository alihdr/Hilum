import os
import shutil
import torch
import pandas as pd
from torchvision import models, transforms
from torchvision.models import AlexNet_Weights
import torch.nn as nn
from PIL import Image
from pathlib import Path


def run(input_dir, model_path, output_dir, class_names,
        num_classes=8, device=None):
    """
    Run AlexNet inference on a folder of images.
    Each image is classified and copied into a subfolder named by predicted class.
    A predictions CSV is saved to output_dir.

    Args:
        input_dir:    folder of input images (.jpg / .png / .jpeg / .bmp)
        model_path:   path to trained AlexNet weights (.pth)
        output_dir:   root output folder — images sorted into output_dir/{class}/
        class_names:  list of class name strings in the same order used during training
                      e.g. ["bl", "br", "dbr", "gr", "imbl", "imy", "lbr", "y"]
        num_classes:  number of output classes (must match training)
        device:       torch device (auto-detected if None)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(output_dir, exist_ok=True)
    for cls in class_names:
        os.makedirs(os.path.join(output_dir, cls), exist_ok=True)

    # Load model
    model = models.alexnet(weights=None)
    model.classifier[6] = nn.Linear(4096, num_classes)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    valid_ext = (".jpg", ".jpeg", ".png", ".bmp")
    records   = []

    for fname in sorted(os.listdir(input_dir)):
        if not fname.lower().endswith(valid_ext):
            continue

        img_path = os.path.join(input_dir, fname)
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception:
            print(f"  Could not open: {fname}")
            continue

        img_tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs     = model(img_tensor)
            _, predicted = torch.max(outputs, 1)
            pred_class  = class_names[predicted.item()]

        dest = os.path.join(output_dir, pred_class, fname)
        shutil.copy2(img_path, dest)
        records.append({"filename": fname, "predicted_class": pred_class})
        print(f"  {fname} → {pred_class}")

    # Save predictions CSV
    csv_path = os.path.join(output_dir, "alexnet_predictions.csv")
    pd.DataFrame(records).to_csv(csv_path, index=False)
    print(f"\nPredictions saved: {csv_path}")
    print(f"Sorted images saved to: {output_dir}")
    print("AlexNet inference complete.")
