import os
import cv2
import shutil
import joblib
import pandas as pd
from pathlib import Path

from classification.ml_features import (
    create_mask_from_white_background,
    extract_colour_features,
    VALID_IMG_EXT,
)


def run(input_dir, model_path, label_encoder_path, features_path, output_dir,
        device=None):
    """
    Run ML inference on a folder of images using a saved scikit-learn pipeline.
    Each image is classified and copied into a subfolder named by predicted class.
    Output includes both the predicted class and all selected feature values
    used to make each prediction, saved as CSV and Excel.

    Args:
        input_dir:           folder of input images
        model_path:          path to saved model (.joblib)
        label_encoder_path:  path to saved LabelEncoder (.joblib)
        features_path:       path to selected_features.csv (produced during training)
        output_dir:          root folder — images copied to output_dir/{class_name}/
    """
    os.makedirs(output_dir, exist_ok=True)

    # Load model, encoder, and selected feature list
    model          = joblib.load(model_path)
    le             = joblib.load(label_encoder_path)
    selected_feats = pd.read_csv(features_path)["selected_features"].tolist()
    class_names    = list(le.classes_)

    print(f"Selected features: {selected_feats}")

    # Create output subfolders
    for cls in class_names:
        os.makedirs(os.path.join(output_dir, cls), exist_ok=True)

    records = []

    for fname in sorted(os.listdir(input_dir)):
        if not fname.lower().endswith(VALID_IMG_EXT):
            continue

        img_path = os.path.join(input_dir, fname)
        img      = cv2.imread(img_path)
        if img is None:
            print(f"  Could not read: {fname}")
            continue

        mask       = create_mask_from_white_background(img)
        feats      = extract_colour_features(img, mask)
        feat_row   = pd.DataFrame([feats])[selected_feats]

        pred_idx   = model.predict(feat_row)[0]
        pred_class = le.inverse_transform([pred_idx])[0]

        dest = os.path.join(output_dir, pred_class, fname)
        shutil.copy2(img_path, dest)

        # Build record: filename + predicted class + all selected feature values
        record = {"filename": fname, "predicted_class": pred_class}
        record.update(feat_row.iloc[0].to_dict())
        records.append(record)

        print(f"  {fname} → {pred_class}")

    # Save predictions as both CSV and Excel
    df_out    = pd.DataFrame(records)
    csv_path  = os.path.join(output_dir, "ml_predictions.csv")
    xlsx_path = os.path.join(output_dir, "ml_predictions.xlsx")
    df_out.to_csv(csv_path,   index=False)
    df_out.to_excel(xlsx_path, index=False)

    print(f"\nPredictions (CSV):   {csv_path}")
    print(f"Predictions (Excel): {xlsx_path}")
    print(f"Sorted images saved to: {output_dir}")
    print("ML inference complete.")
