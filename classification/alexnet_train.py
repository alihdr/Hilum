import os
import csv
import numpy as np
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from torchvision.models import AlexNet_Weights
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
from tqdm import tqdm

# ======================================================
# CONFIGURATION DEFAULTS
# ======================================================
SAVE_DPI = 600


# ======================================================
# CUSTOM DATASET (returns image path alongside image + label)
# ======================================================

class ImageFolderWithPaths(datasets.ImageFolder):
    def __getitem__(self, index):
        original_tuple = super().__getitem__(index)
        path           = self.imgs[index][0]
        return original_tuple + (path,)


# ======================================================
# TRAINING CURVES
# ======================================================

def _save_training_curves(train_losses, val_losses, val_accuracies, save_dir):
    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, train_losses,    label="Train Loss")
    plt.plot(epochs, val_losses,      label="Val Loss")
    plt.plot(epochs, val_accuracies,  label="Val Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.title("Training Curves")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_curves.png"), dpi=SAVE_DPI)
    plt.close()


# ======================================================
# EVALUATION
# ======================================================

def _evaluate(model, loader, device, class_names, save_dir,
              title="Confusion Matrix", save_images=False):
    """Evaluate model, save confusion matrix, classification report, and CSV."""
    model.eval()
    all_preds, all_labels, all_paths = [], [], []

    correct_dir = os.path.join(save_dir, "correct")
    wrong_dir   = os.path.join(save_dir, "wrong")
    if save_images:
        os.makedirs(correct_dir, exist_ok=True)
        os.makedirs(wrong_dir,   exist_ok=True)

    idx = 0
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Evaluating {title}"):
            if len(batch) == 3:
                imgs, labels, paths = batch
            else:
                imgs, labels = batch
                paths = [f"img_{idx + i}" for i in range(len(labels))]

            imgs, labels = imgs.to(device), labels.to(device)
            _, preds     = torch.max(model(imgs), 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_paths.extend(paths)

            if save_images:
                for i in range(imgs.size(0)):
                    pred_label = class_names[preds[i].item()]
                    true_label = class_names[labels[i].item()]
                    subdir     = correct_dir if pred_label == true_label else wrong_dir
                    img_np     = imgs[i].cpu().permute(1, 2, 0).numpy()
                    img_np     = (img_np * np.array([0.229, 0.224, 0.225])) + np.array([0.485, 0.456, 0.406])
                    img_np     = np.clip(img_np, 0, 1)
                    Image.fromarray((img_np * 255).astype(np.uint8)).save(
                        os.path.join(subdir,
                            f"{os.path.basename(paths[i])}_pred_{pred_label}_true_{true_label}.jpg")
                    )
                    idx += 1

    # Confusion matrix
    cm   = confusion_matrix(all_labels, all_preds, normalize="true")
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(cmap="Blues", xticks_rotation=45)
    plt.title(f"AlexNet — {title}")
    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(
        os.path.join(save_dir, f"{title.replace(' ', '_').lower()}.png"), dpi=SAVE_DPI
    )
    plt.close()

    # Classification report
    report = classification_report(
        all_labels, all_preds, target_names=class_names, digits=4, zero_division=0
    )
    with open(os.path.join(save_dir, f"{title.replace(' ', '_').lower()}_report.txt"), "w") as f:
        f.write(report)

    # Predictions CSV
    csv_path = os.path.join(save_dir, f"{title.replace(' ', '_').lower()}_predictions.csv")
    with open(csv_path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["image_path", "true_label", "pred_label"])
        for p, t, r in zip(all_paths, all_labels, all_preds):
            writer.writerow([p, class_names[t], class_names[r]])

    print(f"{title} — saved to {save_dir}")


# ======================================================
# TRAINING
# ======================================================

def train(data_dir, save_dir, num_classes=8, batch_size=32, num_epochs=300,
          lr=0.0001, patience=100, num_workers=2, colour_weighted=True):
    """
    Train AlexNet for hilum colour classification.

    Args:
        data_dir:         root with train/, val/, test/ subfolders
        save_dir:         folder where model weights and outputs are saved
        num_classes:      number of output classes
        batch_size:       images per batch
        num_epochs:       maximum training epochs
        lr:               base learning rate
        patience:         early stopping patience (epochs without val loss improvement)
        num_workers:      DataLoader worker processes
        colour_weighted:  if True, apply 3× learning rate to first two conv layers
                          (shown to improve colour classification performance)
    """
    os.makedirs(save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    transform_train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(45),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    transform_eval = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=transform_train)
    val_dataset   = datasets.ImageFolder(os.path.join(data_dir, "val"),   transform=transform_eval)
    test_dataset  = ImageFolderWithPaths(os.path.join(data_dir, "test"),  transform=transform_eval)

    class_names   = train_dataset.classes
    print(f"Classes: {class_names}")

    train_loader  = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                               num_workers=num_workers, pin_memory=True)
    val_loader    = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False,
                               num_workers=num_workers, pin_memory=True)
    test_loader   = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False,
                               num_workers=num_workers, pin_memory=True)

    # Model
    model = models.alexnet(weights=AlexNet_Weights.DEFAULT)
    model.classifier[6] = nn.Linear(4096, num_classes)
    model = model.to(device)

    # Optimiser — optionally boost LR on colour-sensitive early conv layers
    colour_params = (
        list(model.features[0].parameters()) +
        list(model.features[3].parameters())
    )
    other_params  = [
        p for n, p in model.named_parameters()
        if not any(id(p) == id(cp) for cp in colour_params)
    ]
    colour_lr     = lr * 3 if colour_weighted else lr

    optimizer = optim.Adam([
        {"params": colour_params, "lr": colour_lr},
        {"params": other_params,  "lr": lr},
    ])
    criterion = nn.CrossEntropyLoss()

    best_val_loss    = float("inf")
    patience_counter = 0
    train_losses, val_losses, val_accuracies = [], [], []

    # ── Training loop ──────────────────────────────────────────────────────
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs}"):
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        train_losses.append(running_loss / len(train_loader))

        # Validation
        model.eval()
        val_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs      = model(imgs)
                val_loss     += criterion(outputs, labels).item()
                _, preds     = torch.max(outputs, 1)
                correct      += (preds == labels).sum().item()
                total        += labels.size(0)

        epoch_val_loss = val_loss / len(val_loader)
        epoch_val_acc  = correct / total
        val_losses.append(epoch_val_loss)
        val_accuracies.append(epoch_val_acc)

        print(f"Epoch [{epoch + 1}/{num_epochs}]  "
              f"Train Loss: {train_losses[-1]:.4f}  "
              f"Val Loss: {epoch_val_loss:.4f}  "
              f"Val Acc: {epoch_val_acc:.4f}")

        if epoch_val_loss < best_val_loss:
            best_val_loss    = epoch_val_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(save_dir, "best_model.pth"))
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"Early stopping after {epoch + 1} epochs.")
            break

    torch.save(model.state_dict(), os.path.join(save_dir, "final_model.pth"))
    _save_training_curves(train_losses, val_losses, val_accuracies, save_dir)
    print(f"Models saved: {save_dir}")

    # ── Evaluation ────────────────────────────────────────────────────────
    print("\nEvaluating on validation set...")
    _evaluate(model, val_loader, device, class_names, save_dir,
              title="Validation Confusion Matrix")

    print("\nEvaluating on test set (best model)...")
    best = models.alexnet(weights=None)
    best.classifier[6] = nn.Linear(4096, num_classes)
    best.load_state_dict(
        torch.load(os.path.join(save_dir, "best_model.pth"), map_location=device)
    )
    best = best.to(device)
    _evaluate(best, test_loader, device, class_names, save_dir,
              title="Test Confusion Matrix", save_images=True)

    print("AlexNet training complete.")
