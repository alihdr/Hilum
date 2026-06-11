import gc
import os
import cv2
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans

from segmentation.model import get_model


# ── SHARED HELPERS ─────────────────────────────────────────────────────────────

def _load_model(model_path, device):
    model = get_model(num_classes=2, pretrained=False)
    model.load_state_dict(torch.load(model_path, map_location=device,
                                     weights_only=False))
    model.to(device)
    model.eval()
    return model


def _save_crop(img, box, mask, output_path, bg_value=128):
    """Crop a detected seed onto a solid-colour background and save."""
    x1, y1, x2, y2 = map(int, box)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)

    crop       = img[y1:y2, x1:x2]
    background = np.ones_like(crop) * bg_value
    mask_crop  = mask[y1:y2, x1:x2] > 0.5
    for c in range(3):
        background[..., c][mask_crop] = crop[..., c][mask_crop]

    cv2.imwrite(str(output_path), background)


def _free_gpu(device):
    """Aggressively free GPU memory."""
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    gc.collect()


def _annotate_prediction(image, boxes, rows, cols, mask_tensor, sorted_indices,
                          save_path):
    """
    Draw bounding boxes and row/column labels on the image for QC.
    Builds the mask overlay one mask at a time from the raw GPU tensor
    to avoid holding all masks as numpy arrays simultaneously.
    Uses a single addWeighted call for the full overlay.
    """
    vis        = image.copy()
    font       = cv2.FONT_HERSHEY_SIMPLEX
    color_list = [(255, 0, 0), (0, 255, 0), (0, 0, 255),
                  (255, 255, 0), (255, 0, 255)]

    # Build overlay one mask at a time — never materialise all masks at once
    overlay = np.zeros_like(vis, dtype=np.uint8)
    for i, (orig_idx, row_idx) in enumerate(zip(sorted_indices, rows)):
        color = color_list[(row_idx - 1) % len(color_list)]
        # Pull single mask from GPU tensor, threshold, discard immediately
        mask_np = (mask_tensor[orig_idx, 0].cpu().numpy() > 0.5)
        overlay[mask_np] = color
        del mask_np

    vis = cv2.addWeighted(vis, 1.0, overlay, 0.25, 0)
    del overlay

    # Draw boxes and labels
    for box, row_idx, col_idx in zip(boxes, rows, cols):
        x1, y1, x2, y2 = map(int, box)
        color = color_list[(row_idx - 1) % len(color_list)]
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label = f"r{row_idx} c{col_idx}"
        cv2.putText(vis, label, (x1 + 5, y1 + 20), font, 0.6,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, label, (x1 + 5, y1 + 20), font, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)

    cv2.imwrite(str(save_path), vis)
    del vis


# ── GRID INFERENCE ─────────────────────────────────────────────────────────────

def run_grid(input_dir, model_path, excel_path, crops_dir, predictions_dir,
             csv_path, conf_thresh=0.5, num_rows=5, num_cols=21, device=None):
    """
    Seed inference for grid-layout tray images.
    Detects seeds, assigns each a row and column via KMeans clustering,
    maps columns to taxa names from an Excel file, and saves individually
    named seed crops. Also saves an annotated QC prediction image per tray.

    Memory strategy: masks are never all held in RAM simultaneously.
    Each mask is pulled from the GPU tensor individually, used, and
    discarded immediately. This keeps peak RAM proportional to one mask
    rather than num_detections × image_size.

    Output crop filename format: {image_name}_{taxa}_row{row}.png

    Args:
        input_dir:       folder of tray .JPG images
        model_path:      path to trained seed model weights (.pth)
        excel_path:      Excel file mapping image name → column index → taxa name
        crops_dir:       folder to save individual taxa-named seed crops
        predictions_dir: folder to save annotated QC tray images
        csv_path:        path to save the results CSV
        conf_thresh:     minimum detection confidence score
        num_rows:        expected number of seed rows in the tray
        num_cols:        expected number of seed columns in the tray
        device:          torch device (auto-detected if None)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Device: {device}", flush=True)
    os.makedirs(crops_dir,       exist_ok=True)
    os.makedirs(predictions_dir, exist_ok=True)

    model      = _load_model(model_path, device)
    mapping_df = pd.read_excel(excel_path, dtype={"seed_img": str})
    mapping_df["seed_img"] = mapping_df["seed_img"].str.strip()

    image_files = sorted(
        list(Path(input_dir).glob("*.JPG")) +
        list(Path(input_dir).glob("*.jpg")) +
        list(Path(input_dir).glob("*.png"))
    )
    print(f"Found {len(image_files)} images in {input_dir}", flush=True)

    records = []

    for image_path in image_files:
        basename = image_path.stem
        print(f"\nProcessing {image_path.name}", flush=True)

        img = cv2.imread(str(image_path))
        if img is None:
            print(f"  Skipping: image unreadable.", flush=True)
            continue

        print(f"  Image size: {img.shape[1]}x{img.shape[0]}", flush=True)

        img_tensor = (
            torch.as_tensor(img / 255.0, dtype=torch.float32)
            .permute(2, 0, 1)
            .to(device)
        )

        print(f"  Running model inference...", flush=True)
        with torch.inference_mode():
            output = model([img_tensor])[0]

        # ── Free image tensor from GPU immediately after inference ────────────
        del img_tensor
        _free_gpu(device)

        # Keep boxes and scores as numpy — small memory footprint
        # Keep masks on GPU as a tensor — do NOT convert all to numpy at once
        boxes       = output["boxes"].cpu().numpy()
        scores      = output["scores"].cpu().numpy()
        mask_tensor = output["masks"]  # stays on GPU, shape [N, 1, H, W]

        # Confidence threshold — work with index arrays to avoid slicing masks
        keep_indices = np.where(scores > conf_thresh)[0]
        boxes        = boxes[keep_indices]
        scores       = scores[keep_indices]
        # Keep track of original GPU tensor indices
        gpu_indices  = keep_indices

        print(f"  {len(boxes)} seeds detected (conf > {conf_thresh}).",
              flush=True)

        if len(boxes) == 0:
            del mask_tensor, output
            _free_gpu(device)
            print(f"  No detections above threshold — skipping.", flush=True)
            continue

        # ── Row / column assignment via KMeans (boxes only, no masks) ─────────
        centers_y = (boxes[:, 1] + boxes[:, 3]) / 2
        centers_x = (boxes[:, 0] + boxes[:, 2]) / 2

        actual_rows = min(num_rows, len(boxes))
        if actual_rows < num_rows:
            print(f"  Warning: {len(boxes)} detections < {num_rows} expected "
                  f"rows. Using {actual_rows} clusters.", flush=True)

        print(f"  Running KMeans ({actual_rows} row clusters)...", flush=True)
        kmeans     = KMeans(n_clusters=actual_rows, random_state=0,
                            n_init=10).fit(centers_y.reshape(-1, 1))
        row_labels = kmeans.labels_
        row_order  = np.argsort(
            [centers_y[row_labels == i].mean() for i in range(actual_rows)]
        )

        expected_cols = np.linspace(centers_x.min(), centers_x.max(), num_cols)

        # Build sorted order — store local indices into boxes/gpu_indices arrays
        sorted_local, rows, cols = [], [], []
        for row_idx, cluster_id in enumerate(row_order):
            row_inds = np.where(row_labels == cluster_id)[0]
            row_x    = centers_x[row_inds]
            assigned = np.array([
                np.argmin(np.abs(expected_cols - x)) + 1 for x in row_x
            ])
            order = np.argsort(row_x)
            for local_idx, col_id in zip(row_inds[order], assigned[order]):
                sorted_local.append(int(local_idx))
                rows.append(row_idx + 1)
                cols.append(int(col_id))
            print(f"  Row {row_idx + 1:02d}: columns → "
                  f"{assigned[order].tolist()}", flush=True)

        sorted_tuples = sorted(
            zip(sorted_local, rows, cols), key=lambda x: (x[1], x[2])
        )
        sorted_local = [i for i, _, _ in sorted_tuples]
        rows         = [r for _, r, _ in sorted_tuples]
        cols         = [c for _, _, c in sorted_tuples]
        boxes_sorted = np.array([boxes[i]  for i in sorted_local])
        scores_sorted = np.array([scores[i] for i in sorted_local])

        # Map local indices back to original GPU tensor indices
        gpu_sorted = [gpu_indices[i] for i in sorted_local]

        # ── QC prediction image — one mask at a time from GPU tensor ──────────
        print(f"  Saving prediction image...", flush=True)
        pred_path = Path(predictions_dir) / f"{basename}_prediction.jpg"
        _annotate_prediction(img, boxes_sorted, rows, cols,
                             mask_tensor, gpu_sorted, pred_path)
        print(f"  Prediction image saved: {pred_path}", flush=True)

        # ── Taxa mapping ──────────────────────────────────────────────────────
        taxa_map = mapping_df[mapping_df["seed_img"] == basename]
        if taxa_map.empty:
            print(f"  No taxa mapping found for {basename} — skipping crops.",
                  flush=True)
            del mask_tensor, output
            _free_gpu(device)
            continue
        taxa_dict = dict(zip(taxa_map["seed_img_column"], taxa_map["Taxa"]))

        # ── Save crops one at a time — pull one mask, save, discard ──────────
        print(f"  Saving {len(boxes_sorted)} crops...", flush=True)
        for box, conf, row_idx, col_idx, gpu_idx in zip(
                boxes_sorted, scores_sorted, rows, cols, gpu_sorted):

            # Pull single mask from GPU, convert, discard immediately
            mask_np = mask_tensor[gpu_idx, 0].cpu().numpy()

            taxa     = taxa_dict.get(col_idx, f"Col{col_idx}")
            out_name = f"{basename}_{taxa}_row{row_idx}.png"
            _save_crop(img, box, mask_np, Path(crops_dir) / out_name)

            del mask_np  # discard immediately after saving crop

            x1, y1, x2, y2 = map(int, box)
            records.append({
                "image_name": basename,
                "taxa":       taxa,
                "row":        row_idx,
                "column":     col_idx,
                "bbox_x1": x1, "bbox_y1": y1, "bbox_x2": x2, "bbox_y2": y2,
                "confidence": float(conf),
            })

        print(f"  Done: {len(boxes_sorted)} crops saved.", flush=True)

        # ── Free everything before next image ─────────────────────────────────
        del mask_tensor, output, boxes, scores, boxes_sorted, scores_sorted
        del centers_x, centers_y, row_labels, kmeans
        _free_gpu(device)

    if records:
        pd.DataFrame(records).to_csv(csv_path, index=False)
        print(f"\nCSV saved: {csv_path}")
    else:
        print("\nNo detections recorded — CSV not generated.")

    print("Grid inference complete.")


# ── RANDOM INFERENCE ───────────────────────────────────────────────────────────

def run_random(input_dir, model_path, crops_dir, predictions_dir,
               conf_thresh=0.7, device=None):
    """
    Seed inference for randomly arranged images (no grid, no taxa mapping).
    Seeds are sorted left-to-right and numbered sequentially.
    Uses the same one-mask-at-a-time memory strategy as run_grid.

    Output crop filename format: {image_name}_seed{N}.png

    Args:
        input_dir:       folder of input images (.JPG / .jpg / .png)
        model_path:      path to trained seed model weights (.pth)
        crops_dir:       folder to save individual numbered seed crops
        predictions_dir: folder to save detection overlay images
        conf_thresh:     minimum detection confidence score
        device:          torch device (auto-detected if None)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Device: {device}", flush=True)
    os.makedirs(crops_dir,       exist_ok=True)
    os.makedirs(predictions_dir, exist_ok=True)

    model       = _load_model(model_path, device)
    input_path  = Path(input_dir)
    image_files = sorted(
        list(input_path.glob("*.JPG")) +
        list(input_path.glob("*.jpg")) +
        list(input_path.glob("*.png"))
    )
    print(f"Found {len(image_files)} images in {input_dir}", flush=True)

    for image_path in image_files:
        basename = image_path.stem
        print(f"\nProcessing {image_path.name}", flush=True)

        img = cv2.imread(str(image_path))
        if img is None:
            print(f"  Skipping: image not readable.", flush=True)
            continue

        img_tensor = (
            torch.as_tensor(img / 255.0, dtype=torch.float32)
            .permute(2, 0, 1)
            .to(device)
        )

        print(f"  Running model inference...", flush=True)
        with torch.inference_mode():
            output = model([img_tensor])[0]

        del img_tensor
        _free_gpu(device)

        boxes       = output["boxes"].cpu().numpy()
        scores      = output["scores"].cpu().numpy()
        mask_tensor = output["masks"]

        keep_indices = np.where(scores > conf_thresh)[0]
        boxes        = boxes[keep_indices]
        scores       = scores[keep_indices]
        gpu_indices  = keep_indices

        if len(boxes) == 0:
            del mask_tensor, output
            _free_gpu(device)
            print(f"  No seeds detected.", flush=True)
            continue

        print(f"  {len(boxes)} seeds detected.", flush=True)

        # ── Prediction overlay — one mask at a time ───────────────────────────
        overlay = np.zeros_like(img, dtype=np.uint8)
        for gpu_idx in gpu_indices:
            mask_np = (mask_tensor[gpu_idx, 0].cpu().numpy() > 0.5)
            overlay[mask_np] = (0, 255, 0)
            del mask_np

        vis_img = cv2.addWeighted(img, 1.0, overlay, 0.4, 0)
        del overlay

        for box, score in zip(boxes, scores):
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(vis_img, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(vis_img, f"{score:.2f}", (x1 + 5, y1 + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        pred_out = Path(predictions_dir) / f"{basename}_prediction.jpg"
        cv2.imwrite(str(pred_out), vis_img)
        del vis_img

        # ── Crops sorted left-to-right — one mask at a time ──────────────────
        centers_x  = (boxes[:, 0] + boxes[:, 2]) / 2
        sorted_idx = np.argsort(centers_x)

        for i, local_idx in enumerate(sorted_idx, start=1):
            gpu_idx  = gpu_indices[local_idx]
            mask_np  = mask_tensor[gpu_idx, 0].cpu().numpy()
            out_path = Path(crops_dir) / f"{basename}_seed{i}.png"
            _save_crop(img, boxes[local_idx], mask_np, out_path)
            del mask_np

        print(f"  Prediction image: {pred_out}", flush=True)
        print(f"  Crops saved to: {crops_dir}", flush=True)

        del mask_tensor, output, boxes, scores
        _free_gpu(device)

    print("\nRandom inference complete.")
