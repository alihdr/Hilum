import os
import cv2
import numpy as np
import pandas as pd
from scipy import stats

# ======================================================
# CONFIGURATION DEFAULTS
# ======================================================
THRESHOLD_VALUE   = 240
MIN_OBJECT_AREA   = 100
UPPER_TRIM_PERCENT = 15
VALID_IMG_EXT     = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")


# ======================================================
# MASK GENERATION
# ======================================================

def create_mask_from_white_background(img, thresh=THRESHOLD_VALUE, min_area=MIN_OBJECT_AREA):
    """Generate a boolean mask isolating non-white (object) pixels."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = gray < thresh
    mask = cv2.morphologyEx(
        mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    )
    if mask.sum() < min_area:
        print("  Warning: small object area detected.")
    return mask.astype(bool)


# ======================================================
# STATISTICAL HELPERS
# ======================================================

def upper_trimmed_mean(vals, trim_percent=UPPER_TRIM_PERCENT):
    """Mean excluding the brightest X% of pixels."""
    if vals.size == 0:
        return 0.0
    vals    = vals.astype(np.float32)
    cutoff  = np.percentile(vals, 100 - trim_percent)
    trimmed = vals[vals < cutoff]
    return float(np.mean(trimmed) if trimmed.size > 0 else np.mean(vals))


def safe_stats(vals):
    """Return [mean, std, skewness, upper-trimmed mean]."""
    if vals.size == 0:
        return [0.0, 0.0, 0.0, 0.0]
    vals = vals.astype(np.float32)
    return [
        float(np.mean(vals)),
        float(np.std(vals)),
        float(stats.skew(vals)),
        upper_trimmed_mean(vals),
    ]


def shannon_entropy(channel, mask, bins=32):
    """Shannon entropy of pixel intensity distribution within mask."""
    vals = channel[mask].astype(np.float32)
    if vals.size == 0:
        return 0.0
    vmin, vmax = vals.min(), vals.max()
    if vmax == vmin:
        return 0.0
    hist, _ = np.histogram(vals, bins=bins, range=(vmin, vmax))
    p = hist / (np.sum(hist) + 1e-6)
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


# ======================================================
# FEATURE EXTRACTION (SINGLE IMAGE)
# ======================================================

def extract_colour_features(img_bgr, mask):
    """
    Compute colour moments and entropy across grayscale, RGB, HSV, and LAB
    colour spaces for all pixels within mask.

    Returns a flat dict of feature_name → float.
    """
    features = {}

    # Grayscale
    gray  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    feats = safe_stats(gray[mask])
    features.update({
        "Gray_mean":         feats[0],
        "Gray_std":          feats[1],
        "Gray_skew":         feats[2],
        "Gray_trimmed_mean": feats[3],
        "Gray_entropy":      shannon_entropy(gray, mask),
    })

    # RGB
    R, G, B = cv2.split(img_bgr)
    for name, ch in zip(["R", "G", "B"], [R, G, B]):
        feats = safe_stats(ch[mask])
        features.update({
            f"{name}_mean":         feats[0],
            f"{name}_std":          feats[1],
            f"{name}_skew":         feats[2],
            f"{name}_trimmed_mean": feats[3],
            f"{name}_entropy":      shannon_entropy(ch, mask),
        })

    # HSV
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    for name, ch in zip(["H", "S", "V"], cv2.split(hsv)):
        feats = safe_stats(ch[mask])
        features.update({
            f"{name}_mean":         feats[0],
            f"{name}_std":          feats[1],
            f"{name}_skew":         feats[2],
            f"{name}_trimmed_mean": feats[3],
            f"{name}_entropy":      shannon_entropy(ch, mask),
        })

    # LAB
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    for name, ch in zip(["L", "a", "b"], cv2.split(lab)):
        feats = safe_stats(ch[mask])
        features.update({
            f"{name}_mean":         feats[0],
            f"{name}_std":          feats[1],
            f"{name}_skew":         feats[2],
            f"{name}_trimmed_mean": feats[3],
            f"{name}_entropy":      shannon_entropy(ch, mask),
        })

    return features


# ======================================================
# BATCH EXTRACTION (FULL SPLIT DIRECTORY)
# ======================================================

def extract_split(split_dir, split_name=""):
    """
    Walk a split directory (e.g. data/classification/train/) where each
    subdirectory is a class label, extract features from every image,
    and return a DataFrame.

    Expected structure:
        split_dir/
            class_a/image1.jpg
            class_b/image2.jpg
            ...
    """
    rows = []
    for cls in sorted(os.listdir(split_dir)):
        cls_dir = os.path.join(split_dir, cls)
        if not os.path.isdir(cls_dir):
            continue
        for fname in sorted(os.listdir(cls_dir)):
            if not fname.lower().endswith(VALID_IMG_EXT):
                continue
            path = os.path.join(cls_dir, fname)
            img  = cv2.imread(path)
            if img is None:
                print(f"  Could not read: {path}")
                continue
            mask  = create_mask_from_white_background(img)
            feats = extract_colour_features(img, mask)
            feats["filename"]      = fname
            feats["relative_path"] = os.path.relpath(path, split_dir)
            feats["class"]         = cls
            rows.append(feats)
            print(f"  [{split_name}] {cls}/{fname}")
    return pd.DataFrame(rows)


def extract(data_dir, output_csv=None):
    """
    Extract colour features from train/val/test splits under data_dir
    and optionally save to a CSV.

    Args:
        data_dir:   root directory containing train/, val/, test/ subfolders
        output_csv: path to save combined feature CSV (optional)

    Returns:
        dict with keys "train", "val", "test" → DataFrames
    """
    splits = {}
    for split in ["train", "val", "test"]:
        split_dir = os.path.join(data_dir, split)
        if not os.path.isdir(split_dir):
            print(f"  Split not found, skipping: {split_dir}")
            continue
        print(f"\nExtracting features — {split}")
        splits[split] = extract_split(split_dir, split_name=split)

    if output_csv and splits:
        os.makedirs(os.path.dirname(output_csv), exist_ok=True)
        combined        = pd.concat(splits.values(), ignore_index=True)
        combined["split"] = [
            s for s, df in splits.items() for _ in range(len(df))
        ]
        combined.to_csv(output_csv, index=False)
        print(f"\nFeatures saved: {output_csv}")

    return splits
