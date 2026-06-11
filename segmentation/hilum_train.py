import os
import torch
from torch.utils.data import DataLoader, random_split
from torch.optim.lr_scheduler import MultiStepLR
from torch.cuda.amp import GradScaler, autocast

from segmentation.model import get_model, collate_fn
from segmentation.hilum_dataset import HilumDataset, get_transform


def train(img_dir, mask_dir, save_dir, num_epochs=30, batch_size=4,
          lr=0.005, device=None):
    """
    Train the hilum Mask R-CNN on custom PNG mask annotations.
    Saves a checkpoint after every epoch.

    Args:
        img_dir:    directory of training seed images
        mask_dir:   directory of corresponding binary PNG masks
        save_dir:   folder where epoch checkpoints will be saved
        num_epochs: number of training epochs
        batch_size: images per batch
        lr:         initial learning rate (drops at epochs 15 and 25)
        device:     torch device (auto-detected if None)
    """
    if device is None:
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    os.makedirs(save_dir, exist_ok=True)

    dataset  = HilumDataset(img_dir, mask_dir, get_transform(train=True))
    torch.manual_seed(1)
    n_train  = int(0.8 * len(dataset))
    n_test   = len(dataset) - n_train
    dataset_train, dataset_test = random_split(dataset, [n_train, n_test])

    data_loader = DataLoader(
        dataset_train, batch_size=batch_size, shuffle=True,
        num_workers=8, collate_fn=collate_fn, pin_memory=True,
    )
    DataLoader(
        dataset_test, batch_size=2, shuffle=False,
        num_workers=4, collate_fn=collate_fn, pin_memory=True,
    )

    model     = get_model(num_classes=2, pretrained=True)
    model.to(device)
    params    = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=0.0005)
    scheduler = MultiStepLR(optimizer, milestones=[15, 25], gamma=0.1)
    scaler    = GradScaler()

    print(f"Training hilum model on {n_train} images for {num_epochs} epochs...")

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        for i, (imgs, targets) in enumerate(data_loader):
            imgs    = [img.to(device) for img in imgs]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            optimizer.zero_grad()
            with autocast():
                loss_dict = model(imgs, targets)
                losses    = sum(loss for loss in loss_dict.values())

            scaler.scale(losses).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += losses.item()

            if i % 20 == 0:
                print(f"  Epoch {epoch + 1}, Iter {i}, Loss: {losses.item():.4f}")

        avg_loss = running_loss / len(data_loader)
        print(f"Epoch {epoch + 1}/{num_epochs} finished — Avg Loss: {avg_loss:.4f}")
        scheduler.step()

        checkpoint_path = os.path.join(save_dir, f"maskrcnn_hilum_epoch{epoch + 1}.pth")
        torch.save({
            "epoch":                epoch,
            "model_state_dict":     model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss":                 avg_loss,
        }, checkpoint_path)
        print(f"Checkpoint saved: {checkpoint_path}")

    print("Training complete.")
