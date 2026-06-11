import torch
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler

from segmentation.model import get_model, collate_fn
from segmentation.seed_dataset import CocoSeedDataset


def train(img_dir, ann_file, save_path, num_epochs=20, batch_size=4,
          lr=1e-4, num_workers=0, device=None):
    """
    Train the seed Mask R-CNN on COCO-format polygon annotations.

    Args:
        img_dir:     directory of training images
        ann_file:    path to COCO JSON annotation file
        save_path:   where to save the final model weights (.pth)
        num_epochs:  number of training epochs
        batch_size:  images per batch
        lr:          learning rate
        num_workers: DataLoader worker processes
        device:      torch device (auto-detected if None)
    """
    if device is None:
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    dataset     = CocoSeedDataset(img_dir, ann_file)
    data_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
        collate_fn=collate_fn,
    )

    model     = get_model(num_classes=2, pretrained=True)
    model.to(device)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=lr
    )
    scaler = GradScaler()

    print(f"Training seed model on {len(dataset)} images for {num_epochs} epochs...")

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0

        for imgs, targets in data_loader:
            imgs    = [img.to(device) for img in imgs]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            optimizer.zero_grad()
            with autocast():
                loss_dict = model(imgs, targets)
                losses    = sum(loss for loss in loss_dict.values())

            scaler.scale(losses).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += losses.item()

        avg_loss = total_loss / len(data_loader)
        print(f"Epoch {epoch + 1}/{num_epochs} — Avg Loss: {avg_loss:.4f}")

    torch.save(model.state_dict(), save_path)
    print(f"Model saved: {save_path}")
    return model
