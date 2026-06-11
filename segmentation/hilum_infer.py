import os
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image, ImageDraw, ImageFont

from segmentation.model import get_model


def run(model_path, input_dir, hilum_only_dir, ignored_dir,
        score_threshold=0.5, max_objects=1, device=None):
    """
    Run hilum inference on a folder of individual seed images.

    Confident detections (score >= score_threshold) are tightly cropped
    around the hilum mask, placed on a white background, and saved to
    hilum_only_dir — matching the format expected by the classifiers.

    Low-confidence images are saved with the best bounding box drawn for
    manual review to ignored_dir.

    Args:
        model_path:      path to trained hilum model checkpoint (.pth)
        input_dir:       folder of seed crop images (output of seed inference)
        hilum_only_dir:  folder to save successful hilum extractions
        ignored_dir:     folder to save low-confidence images for manual review
        score_threshold: minimum confidence score to accept a detection
        max_objects:     maximum number of hilum regions to extract per image
        device:          torch device (auto-detected if None)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(hilum_only_dir, exist_ok=True)
    os.makedirs(ignored_dir,    exist_ok=True)

    model      = get_model(num_classes=2, pretrained=False)
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    transform = T.Compose([T.ToTensor()])

    for filename in sorted(os.listdir(input_dir)):
        if not filename.lower().endswith((".png", ".jpg", ".jpeg")):
            continue

        print(f"Processing: {filename}", flush=True)

        try:
            img = Image.open(os.path.join(input_dir, filename)).convert("RGB")
        except Exception as e:
            print(f"  Skipping: could not open ({e})")
            continue

        # Cap image size to prevent slow CPU inference on oversized crops
        MAX_DIM = 1024
        if max(img.size) > MAX_DIM:
            img.thumbnail((MAX_DIM, MAX_DIM), Image.LANCZOS)

        img_tensor = transform(img).to(device)

        with torch.inference_mode():
            prediction = model([img_tensor])

        pred   = prediction[0]
        boxes  = pred["boxes"].cpu().numpy()
        scores = pred["scores"].cpu().numpy()
        masks  = pred["masks"].cpu().numpy()

        valid_indices = np.where(scores >= score_threshold)[0]

        if len(valid_indices) == 0:
            # Save to ignored/ with best box drawn for manual review
            img_pil = img.copy()
            if len(scores) > 0:
                best_idx        = int(np.argmax(scores))
                x1, y1, x2, y2 = boxes[best_idx].astype(int)
                draw            = ImageDraw.Draw(img_pil)
                draw.rectangle([x1, y1, x2, y2], outline="green", width=3)
                try:
                    font = ImageFont.truetype("arial.ttf", 18)
                except Exception:
                    font = ImageFont.load_default()
                draw.text(
                    (x1, max(0, y1 - 20)),
                    f"{scores[best_idx]:.2f}",
                    fill="green",
                    font=font,
                )
            img_pil.save(os.path.join(ignored_dir, filename))
            best = scores[0] if len(scores) > 0 else 0
            print(f"  Ignored (best score: {best:.2f} < {score_threshold})")
            continue

        # ── Extract hilum: tight crop around mask on white background ─────────
        sorted_indices   = valid_indices[np.argsort(-scores[valid_indices])]
        selected_indices = sorted_indices[:max_objects]
        img_np           = np.array(img)

        for idx in selected_indices:
            mask = (masks[idx, 0] > 0.7).astype(np.uint8)

            # Tight bounding box around the hilum mask
            rows = np.any(mask, axis=1)
            cols = np.any(mask, axis=0)

            if not rows.any() or not cols.any():
                print(f"  Skipping: empty mask.")
                continue

            y1_m, y2_m = np.where(rows)[0][[0, -1]]
            x1_m, x2_m = np.where(cols)[0][[0, -1]]

            # Small padding so hilum isn't flush against the edge
            pad  = 0
            y1_m = max(0, y1_m - pad)
            y2_m = min(img_np.shape[0], y2_m + pad)
            x1_m = max(0, x1_m - pad)
            x2_m = min(img_np.shape[1], x2_m + pad)

            # Crop image and mask to tight bounding box
            crop_img  = img_np[y1_m:y2_m, x1_m:x2_m]
            crop_mask = mask[y1_m:y2_m, x1_m:x2_m]

            # Apply white background within crop
            white_crop = np.ones_like(crop_img) * 255
            for c in range(3):
                white_crop[:, :, c] = np.where(
                    crop_mask == 1,
                    crop_img[:, :, c],
                    white_crop[:, :, c],
                )

        Image.fromarray(white_crop.astype(np.uint8)).save(
            os.path.join(hilum_only_dir, filename)
        )
        print(f"  Extracted: {filename} ({len(selected_indices)} object(s))")

    print("\nHilum inference complete.")
