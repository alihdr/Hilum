"""
Hilum Image-Based Classification Pipeline
==========================================
Run a specific stage by passing its name as an argument:

    python main.py seed_preprocess
    python main.py seed_train
    python main.py seed_grid_infer
    python main.py seed_random_infer
    python main.py hilum_preprocess
    python main.py hilum_train
    python main.py hilum_infer
    python main.py ml_train
    python main.py ml_infer
    python main.py alexnet_train
    python main.py alexnet_infer

Pipeline order:
    1.  seed_preprocess    — convert COCO annotations to PNG masks (QC)
    2.  seed_train         — train the seed Mask R-CNN
    3a. seed_grid_infer    — grid layout: taxa-named crops from tray images
    3b. seed_random_infer  — random layout: numbered crops
    4.  hilum_preprocess   — apply binary masks, white background
    5.  hilum_train        — train the hilum Mask R-CNN
    6.  hilum_infer        — extract hilum regions from seed crops
    7.  ml_train           — train ML classifiers, save best model
    8.  ml_infer           — ML inference on hilum images
    9.  alexnet_train      — train AlexNet classifier
    10. alexnet_infer      — AlexNet inference on hilum images
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ── MODEL WEIGHTS ──────────────────────────────────────────────────────────────
SEED_MODEL    = ROOT / "models" / "seed_mask_rcnn_final.pth"
HILUM_MODEL   = ROOT / "models" / "maskrcnn_hilum_epoch30.pth"
ALEXNET_MODEL = ROOT / "models" / "best_model_alexnet.pth"
ML_MODEL      = ROOT / "models" / "best_model_GradientBoosting.joblib"
ML_ENCODER    = ROOT / "models" / "label_encoder.joblib"
ML_FEATURES   = ROOT / "models" / "selected_features.csv"

# ── INPUT DATA ─────────────────────────────────────────────────────────────────
SEED_TRAIN_IMGS    = ROOT / "data" / "seed_training"  / "images"
SEED_TRAIN_ANN     = ROOT / "data" / "seed_training"  / "coco_merged.json"
SEED_TRAIN_MASKS   = ROOT / "data" / "seed_training"  / "masks"

HILUM_TRAIN_IMGS   = ROOT / "data" / "hilum_training" / "clean_seeds"
HILUM_TRAIN_MASKS  = ROOT / "data" / "hilum_training" / "masks"
HILUM_TRAIN_MASKED = ROOT / "data" / "hilum_training" / "masked_white_bg"

SEED_GRID_INPUT    = ROOT / "data" / "input_seed_grid"
SEED_GRID_EXCEL    = ROOT / "data" / "input_seed_grid" / "MAGIC_seed.xlsx"
SEED_RAND_INPUT    = ROOT / "data" / "input_seed_random"

CLASS_TRAIN_DATA   = ROOT / "data" / "classification_dataset"

# ── CLASS NAMES (must match order used during AlexNet training) ────────────────
ALEXNET_CLASSES = ["bl", "br", "dbr", "gr", "imbl", "imy", "lbr", "y"]

# ── OUTPUTS ────────────────────────────────────────────────────────────────────
SEED_GRID_CROPS   = ROOT / "output" / "seed_grid"   / "crops"
SEED_GRID_PRED    = ROOT / "output" / "seed_grid"   / "predictions"
SEED_GRID_CSV     = ROOT / "output" / "seed_grid"   / "seed_results.csv"

SEED_RAND_CROPS   = ROOT / "output" / "seed_random" / "crops"
SEED_RAND_PRED    = ROOT / "output" / "seed_random" / "predictions"

HILUM_ONLY        = ROOT / "output" / "hilum" / "hilum_only"
HILUM_IGNORED     = ROOT / "output" / "hilum" / "ignored"

ML_OUT_TRAIN      = ROOT / "output" / "classification" / "ml"
ML_OUT_INFER      = ROOT / "output" / "classification" / "ml"      / "inference"
ALEXNET_OUT_TRAIN = ROOT / "output" / "classification" / "alexnet"
ALEXNET_OUT_INFER = ROOT / "output" / "classification" / "alexnet"  / "inference"


# ── STAGE FUNCTIONS ────────────────────────────────────────────────────────────

def seed_preprocess():
    from segmentation import seed_preprocess as sp
    sp.coco_to_masks(
        coco_json=str(SEED_TRAIN_ANN),
        image_dir=str(SEED_TRAIN_IMGS),
        output_dir=str(SEED_TRAIN_MASKS),
    )

def seed_train():
    from segmentation import seed_train as st
    st.train(
        img_dir=str(SEED_TRAIN_IMGS),
        ann_file=str(SEED_TRAIN_ANN),
        save_path=str(SEED_MODEL),
        num_epochs=20,
    )

def seed_grid_infer():
    from segmentation import seed_infer as si
    si.run_grid(
        input_dir=str(SEED_GRID_INPUT),
        model_path=str(SEED_MODEL),
        excel_path=str(SEED_GRID_EXCEL),
        crops_dir=str(SEED_GRID_CROPS),
        predictions_dir=str(SEED_GRID_PRED),
        csv_path=str(SEED_GRID_CSV),
    )

def seed_random_infer():
    from segmentation import seed_infer as si
    si.run_random(
        input_dir=str(SEED_RAND_INPUT),
        model_path=str(SEED_MODEL),
        crops_dir=str(SEED_RAND_CROPS),
        predictions_dir=str(SEED_RAND_PRED),
    )

def hilum_preprocess():
    from segmentation import hilum_preprocess as hp
    hp.apply_masks(
        mask_dir=str(HILUM_TRAIN_MASKS),
        img_dir=str(HILUM_TRAIN_IMGS),
        output_dir=str(HILUM_TRAIN_MASKED),
    )

def hilum_train():
    from segmentation import hilum_train as ht
    ht.train(
        img_dir=str(HILUM_TRAIN_IMGS),
        mask_dir=str(HILUM_TRAIN_MASKS),
        save_dir=str(ROOT / "models"),
        num_epochs=30,
    )

def hilum_infer():
    from segmentation import hilum_infer as hi
    hi.run(
        model_path=str(HILUM_MODEL),
        input_dir=str(SEED_GRID_CROPS),   # change to SEED_RAND_CROPS if needed
        hilum_only_dir=str(HILUM_ONLY),
        ignored_dir=str(HILUM_IGNORED),
        score_threshold=0.70,
        max_objects=1,
    )

def ml_train():
    from classification import ml_train as mt
    mt.train(
        data_dir=str(CLASS_TRAIN_DATA),
        save_dir=str(ML_OUT_TRAIN),
        models_dir=str(ROOT / "models"),
    )

def ml_infer():
    from classification import ml_infer as mi
    mi.run(
        input_dir=str(HILUM_ONLY),
        model_path=str(ML_MODEL),
        label_encoder_path=str(ML_ENCODER),
        features_path=str(ML_FEATURES),
        output_dir=str(ML_OUT_INFER),
    )

def alexnet_train():
    from classification import alexnet_train as at
    at.train(
        data_dir=str(CLASS_TRAIN_DATA),
        save_dir=str(ALEXNET_OUT_TRAIN),
        num_classes=len(ALEXNET_CLASSES),
        colour_weighted=True,
    )

def alexnet_infer():
    from classification import alexnet_infer as ai
    ai.run(
        input_dir=str(HILUM_ONLY),
        model_path=str(ALEXNET_MODEL),
        output_dir=str(ALEXNET_OUT_INFER),
        class_names=ALEXNET_CLASSES,
        num_classes=len(ALEXNET_CLASSES),
    )


# ── STAGE REGISTRY ─────────────────────────────────────────────────────────────

STAGES = {
    "seed_preprocess":   seed_preprocess,
    "seed_train":        seed_train,
    "seed_grid_infer":   seed_grid_infer,
    "seed_random_infer": seed_random_infer,
    "hilum_preprocess":  hilum_preprocess,
    "hilum_train":       hilum_train,
    "hilum_infer":       hilum_infer,
    "ml_train":          ml_train,
    "ml_infer":          ml_infer,
    "alexnet_train":     alexnet_train,
    "alexnet_infer":     alexnet_infer,
}


# ── ENTRY POINT ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("\nUsage: python main.py <stage>\n")
        print("Available stages:")
        for name in STAGES:
            print(f"  {name}")
        sys.exit(1)

    stage = sys.argv[1].lower()

    if stage not in STAGES:
        print(f"\nUnknown stage: '{stage}'")
        print("\nAvailable stages:")
        for name in STAGES:
            print(f"  {name}")
        sys.exit(1)

    print(f"\nRunning stage: {stage}\n")
    STAGES[stage]()
