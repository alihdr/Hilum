import os
import joblib
import numpy as np
import pandas as pd
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import RFE
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay,
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from classification.ml_features import extract_split

# ======================================================
# CONFIGURATION DEFAULTS
# ======================================================
CLASS_ORDER  = ["bl", "imbl", "dbr", "br", "lbr", "gr", "imy", "y"]
RANDOM_STATE = 42
CORR_THRESH  = 0.95
TOP_K_RFE    = 10
DPI          = 600


# ======================================================
# HELPERS
# ======================================================

def _reorder_cm(cm, old_labels, new_order):
    """Reorder confusion matrix rows/columns to match new_order."""
    idx = [old_labels.index(c) for c in new_order if c in old_labels]
    return cm[np.ix_(idx, idx)], [new_order[i] for i in range(len(idx))]


def _save_cm(cm, labels, title, save_path):
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(
        cmap="Blues", xticks_rotation=45
    )
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=DPI)
    plt.close()


# ======================================================
# TRAINING
# ======================================================

def train(data_dir, save_dir, models_dir=None, top_k_rfe=TOP_K_RFE,
          corr_thresh=CORR_THRESH, random_state=RANDOM_STATE):
    """
    Full ML training pipeline:
      1. Extract colour features from train/val/test splits
      2. Run RFE to select top-K features
      3. Apply Spearman correlation redundancy filtering
      4. Train RandomForest, SVM, LogisticRegression, GradientBoosting
      5. Evaluate each on validation and test sets
      6. Save best model, label encoder, plots, and reports

    Args:
        data_dir:      root with train/, val/, test/ subfolders (class subfolders inside each)
        save_dir:      folder where all training outputs will be saved
        models_dir:    folder where inference artefacts are saved (selected_features.csv,
                       best model .joblib, label_encoder.joblib). Defaults to a models/
                       folder at the project root (sibling of save_dir's grandparent).
        top_k_rfe:     number of features to select via RFE
        corr_thresh:   Spearman correlation threshold for redundancy filtering
        random_state:  random seed
    """
    plots_dir = os.path.join(save_dir, "plots")
    os.makedirs(save_dir,   exist_ok=True)
    os.makedirs(plots_dir,  exist_ok=True)

    # models_dir defaults to project_root/models/ (two levels up from save_dir)
    if models_dir is None:
        models_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(save_dir))), "models"
        )
    os.makedirs(models_dir, exist_ok=True)
    print(f"Inference artefacts will be saved to: {models_dir}")

    # ── Feature extraction ───────────────────────────────────────────────────
    print("Extracting features (train/val/test)...")
    df_train = extract_split(os.path.join(data_dir, "train"), "train")
    df_val   = extract_split(os.path.join(data_dir, "val"),   "val")
    df_test  = extract_split(os.path.join(data_dir, "test"),  "test")

    xlsx_path = os.path.join(save_dir, "features.xlsx")
    with pd.ExcelWriter(xlsx_path, engine="xlsxwriter") as xw:
        df_train.to_excel(xw, sheet_name="Train", index=False)
        df_val.to_excel(xw,   sheet_name="Val",   index=False)
        df_test.to_excel(xw,  sheet_name="Test",  index=False)
    print(f"Features saved: {xlsx_path}")

    # ── Data preparation ─────────────────────────────────────────────────────
    non_feat  = ["filename", "relative_path", "class"]
    X_train   = df_train.drop(columns=[c for c in non_feat if c in df_train.columns])
    X_val     = df_val.drop(columns=[c for c in non_feat if c in df_val.columns])
    X_test    = df_test.drop(columns=[c for c in non_feat if c in df_test.columns])

    le        = LabelEncoder()
    y_train   = le.fit_transform(df_train["class"])
    y_val     = le.transform(df_val["class"])
    y_test    = le.transform(df_test["class"])
    class_names = list(le.classes_)

    # ── RFE feature selection ────────────────────────────────────────────────
    print(f"\nRunning RFE (top {top_k_rfe} features)...")
    rfe_est = RandomForestClassifier(n_estimators=500, random_state=random_state, n_jobs=-1)
    rfe     = RFE(estimator=rfe_est, n_features_to_select=top_k_rfe, step=1)
    rfe.fit(X_train, y_train)

    rfe_df = pd.DataFrame({
        "Feature":  X_train.columns,
        "RFE_Rank": rfe.ranking_,
        "Selected": rfe.support_,
    }).sort_values("RFE_Rank")
    rfe_df.to_csv(os.path.join(save_dir, "rfe_feature_ranking.csv"), index=False)

    top_features = list(rfe_df["Feature"].head(top_k_rfe))
    print(f"Top {top_k_rfe} features: {top_features}")

    rfe_imp = pd.DataFrame({
        "Feature":   X_train.columns[rfe.support_],
        "Importance": rfe.estimator_.feature_importances_,
    }).sort_values("Importance", ascending=False)
    plt.figure(figsize=(8, 5))
    sns.barplot(data=rfe_imp, x="Importance", y="Feature")
    plt.title(f"Top-{top_k_rfe} Feature Importance (RFE)")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "rfe_importance.png"), dpi=DPI)
    plt.close()

    # ── Spearman correlation filtering ───────────────────────────────────────
    print(f"\nSpearman correlation filtering (threshold={corr_thresh})...")
    corr    = X_train[top_features].corr(method="spearman").abs()
    upper   = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = set()
    for col in upper.columns:
        for idx, val in upper[col].items():
            if val > corr_thresh:
                rank_col = rfe_df.loc[rfe_df["Feature"] == col, "RFE_Rank"].values[0]
                rank_idx = rfe_df.loc[rfe_df["Feature"] == idx, "RFE_Rank"].values[0]
                to_drop.add(col if rank_col > rank_idx else idx)

    selected = [f for f in top_features if f not in to_drop]
    print(f"Dropped {len(to_drop)} correlated features. Final: {selected}")

    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, cmap="coolwarm", center=0, annot=True, fmt=".2f")
    plt.title("Spearman Correlation — Top Features")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "spearman_correlation.png"), dpi=DPI)
    plt.close()

    Xtr = X_train[selected]
    Xva = X_val[selected]
    Xte = X_test[selected]

    # Save selected feature list to training output and models/
    pd.DataFrame({"selected_features": selected}).to_csv(
        os.path.join(save_dir, "selected_features.csv"), index=False
    )
    pd.DataFrame({"selected_features": selected}).to_csv(
        os.path.join(models_dir, "selected_features.csv"), index=False
    )

    # ── Model training and evaluation ────────────────────────────────────────
    classifiers = {
        "RandomForest":       RandomForestClassifier(n_estimators=500, random_state=random_state),
        "SVM_RBF":            SVC(kernel="rbf", probability=True, random_state=random_state),
        "LogisticRegression": LogisticRegression(max_iter=2000, random_state=random_state),
        "GradientBoosting":   GradientBoostingClassifier(random_state=random_state),
    }

    results                              = []
    best_model, best_name, best_acc      = None, None, -1

    for name, clf in classifiers.items():
        print(f"\nTraining {name}...")
        pipe = Pipeline([("scaler", StandardScaler()), ("model", clf)])
        pipe.fit(Xtr, y_train)

        # Validation
        y_val_pred = pipe.predict(Xva)
        val_acc    = accuracy_score(y_val, y_val_pred)
        val_f1     = f1_score(y_val, y_val_pred, average="weighted")

        with open(os.path.join(save_dir, f"{name}_val_report.txt"), "w") as f:
            f.write(classification_report(y_val, y_val_pred, target_names=class_names, digits=4))

        cm_val, ordered_labels = _reorder_cm(
            confusion_matrix(y_val, y_val_pred, normalize="true"), class_names, CLASS_ORDER
        )
        _save_cm(cm_val, ordered_labels, f"{name} — Validation",
                 os.path.join(plots_dir, f"{name}_val_cm.png"))

        # Refit on train+val then test
        pipe.fit(
            pd.concat([Xtr, Xva]),
            np.concatenate([y_train, y_val]),
        )
        y_test_pred = pipe.predict(Xte)
        test_acc    = accuracy_score(y_test, y_test_pred)
        test_f1     = f1_score(y_test, y_test_pred, average="weighted")

        with open(os.path.join(save_dir, f"{name}_test_report.txt"), "w") as f:
            f.write(classification_report(y_test, y_test_pred, target_names=class_names, digits=4))

        cm_test, ordered_labels = _reorder_cm(
            confusion_matrix(y_test, y_test_pred, normalize="true"), class_names, CLASS_ORDER
        )
        _save_cm(cm_test, ordered_labels, f"{name} — Test",
                 os.path.join(plots_dir, f"{name}_test_cm.png"))

        results.append({
            "Model": name, "Val_Acc": val_acc, "Test_Acc": test_acc,
            "Val_F1": val_f1, "Test_F1": test_f1,
        })
        print(f"  Val Acc: {val_acc:.4f} | Test Acc: {test_acc:.4f}")

        if test_acc > best_acc:
            best_acc, best_model, best_name = test_acc, pipe, name

    # ── Summary and best model ───────────────────────────────────────────────
    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(save_dir, "model_results.csv"), index=False)

    plt.figure(figsize=(8, 5))
    sns.barplot(x="Model", y="Test_Acc", data=results_df)
    plt.title("Model Test Accuracy")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "model_comparison.png"), dpi=DPI)
    plt.close()

    print(f"\nBest model: {best_name} (Test Acc={best_acc:.4f})")

    # Refit best model on train+val before saving
    best_model.fit(
        pd.concat([Xtr, Xva]),
        np.concatenate([y_train, y_val]),
    )
    joblib.dump(best_model, os.path.join(save_dir,    f"best_model_{best_name}.joblib"))
    joblib.dump(le,         os.path.join(save_dir,    "label_encoder.joblib"))
    joblib.dump(best_model, os.path.join(models_dir,  f"best_model_{best_name}.joblib"))
    joblib.dump(le,         os.path.join(models_dir,  "label_encoder.joblib"))
    print(f"Model saved: {save_dir}/best_model_{best_name}.joblib")
    print(f"Inference artefacts copied to: {models_dir}")

    # ── Correct / wrong prediction images ───────────────────────────────────
    correct_dir = os.path.join(save_dir, "correct")
    wrong_dir   = os.path.join(save_dir, "wrong")
    os.makedirs(correct_dir, exist_ok=True)
    os.makedirs(wrong_dir,   exist_ok=True)

    best_pred = best_model.predict(Xte)
    for rel, y_t, y_p in zip(df_test["relative_path"], y_test, best_pred):
        src     = os.path.join(data_dir, "test", rel)
        dst_dir = correct_dir if y_t == y_p else wrong_dir
        stem, ext = os.path.splitext(os.path.basename(src))
        dst     = os.path.join(
            dst_dir,
            f"{stem}_pred_{class_names[y_p]}_true_{class_names[y_t]}{ext}",
        )
        try:
            Image.open(src).convert("RGB").save(dst)
        except Exception:
            pass

    print("Correct/wrong prediction images saved.")
    print("ML training complete.")
