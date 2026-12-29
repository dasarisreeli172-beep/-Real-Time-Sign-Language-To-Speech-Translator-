"""Model training and evaluation pipeline for SignVoice AI.

Trains and evaluates both:
1. Single-Hand Model (31 classes: A-Z + 4 words + SPEAK command) -> models/sign_model.joblib
2. Double-Hand Model (8 classes: BOOK, HELP, LOVE, MEET, MORE, PLAY, STOP, WORK) -> models/dual_sign_model.joblib
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from collect_data import (
    DATASET_PATH,
    DUAL_DATASET_PATH,
    DUAL_LANDMARK_COLUMNS,
    LANDMARK_COLUMNS,
    generate_base_dataset,
)
from predict import (
    DEFAULT_DUAL_MODEL_PATH,
    DEFAULT_MODEL_PATH,
    extract_dual_feature_matrix,
    extract_dual_ood_features,
    extract_feature_matrix,
    extract_ood_shape_features,
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
METRICS_JSON_PATH = MODELS_DIR / "metrics.json"
CONFUSION_MATRIX_PNG = MODELS_DIR / "confusion_matrix.png"
DUAL_CONFUSION_MATRIX_PNG = MODELS_DIR / "dual_confusion_matrix.png"


def _save_confusion_matrix_plot(
    cm: np.ndarray,
    labels: list[str],
    output_path: Path,
    title: str,
) -> None:
    """Render and save a confusion matrix heatmap to disk."""
    size = max(7, min(14, int(len(labels) * 0.55)))
    fig, ax = plt.subplots(figsize=(size, size * 0.82))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    display_labels = [lbl.replace("_", " ") for lbl in labels]
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=display_labels,
        yticklabels=display_labels,
        ylabel="True Sign",
        xlabel="Predicted Sign",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=8,
            )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _calibrate_ood_thresholds(
    X_train_feat: np.ndarray,
    y_train: np.ndarray,
    classes: list[str],
    shape_extractor: Callable[[np.ndarray], np.ndarray],
    margin_multiplier: float = 2.1,
) -> tuple[StandardScaler, dict[str, np.ndarray], dict[str, float]]:
    """Compute standardized per-class centroids and limits on z-free geometric shape features."""
    X_shape = np.vstack([shape_extractor(row) for row in X_train_feat])
    ood_scaler = StandardScaler()
    X_scaled = ood_scaler.fit_transform(X_shape)

    centroids: dict[str, np.ndarray] = {}
    limits: dict[str, float] = {}
    for cls in classes:
        cls_points = X_scaled[y_train == cls]
        centroid = np.mean(cls_points, axis=0)
        dists = np.linalg.norm(cls_points - centroid, axis=1)
        p99 = float(np.percentile(dists, 99))
        centroids[cls] = centroid.astype(np.float32)
        limits[cls] = max(p99 * margin_multiplier, 9.0)

    return ood_scaler, centroids, limits


def _train_single_task(
    title: str,
    dataset_path: Path,
    feature_columns: list[str],
    feature_fn: Callable[[np.ndarray], np.ndarray],
    ood_shape_fn: Callable[[np.ndarray], np.ndarray],
    model_path: Path,
    cm_plot_path: Path,
    confidence_threshold: float,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Shared training, comparison, OOD calibration, and export pipeline."""
    df = pd.read_csv(dataset_path)
    missing_cols = [c for c in ["label", *feature_columns] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"{dataset_path} missing expected columns: {missing_cols[:5]}")

    df = df.dropna().reset_index(drop=True)
    X_raw = df[feature_columns].to_numpy(dtype=np.float32)
    y = df["label"].astype(str).to_numpy()

    print(f"\n=== [{title}] Loaded {len(df)} samples across {len(np.unique(y))} classes ===")
    X_feat = feature_fn(X_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X_feat,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    print(f"Train samples: {len(X_train)} | Test samples: {len(X_test)}")

    candidates: dict[str, Pipeline] = {
        "MLPClassifier": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(
                hidden_layer_sizes=(128, 64),
                activation="relu",
                max_iter=400,
                early_stopping=True,
                random_state=random_state,
            )),
        ]),
        "SVM (RBF)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", CalibratedClassifierCV(
                SVC(C=6.0, kernel="rbf", random_state=random_state),
                cv=3,
                ensemble=False,
            )),
        ]),
        "RandomForest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=200,
                min_samples_leaf=2,
                random_state=random_state,
                n_jobs=-1,
            )),
        ]),
    }

    best_name = ""
    best_pipeline: Pipeline | None = None
    best_acc = -1.0
    best_pred: np.ndarray | None = None

    print(f"--- [{title}] Training & Comparing Classifiers ---")
    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        acc = float(accuracy_score(y_test, preds))
        print(f"  {name:16s} -> Test Accuracy: {acc * 100:.2f}%")
        if acc > best_acc:
            best_acc = acc
            best_name = name
            best_pipeline = pipe
            best_pred = preds

    assert best_pipeline is not None and best_pred is not None
    classes = list(best_pipeline.classes_)

    precision = float(precision_score(y_test, best_pred, average="weighted", zero_division=0))
    recall = float(recall_score(y_test, best_pred, average="weighted", zero_division=0))
    f1 = float(f1_score(y_test, best_pred, average="weighted", zero_division=0))
    cm = confusion_matrix(y_test, best_pred, labels=classes)

    print(f"\n[{title}] Selected Best Model: {best_name}")
    print(f"Accuracy : {best_acc * 100:.2f}% | Precision: {precision * 100:.2f}% | Recall: {recall * 100:.2f}% | F1: {f1 * 100:.2f}%")
    print(classification_report(y_test, best_pred, zero_division=0))

    ood_scaler, class_centroids, centroid_limits = _calibrate_ood_thresholds(
        X_train, y_train, classes, shape_extractor=ood_shape_fn
    )

    metrics_payload: dict[str, Any] = {
        "model_name": best_name,
        "accuracy": round(best_acc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "num_classes": len(classes),
        "classes": classes,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "confusion_matrix": cm.tolist(),
    }

    bundle: dict[str, Any] = {
        "pipeline": best_pipeline,
        "classes": classes,
        "confidence_threshold": float(confidence_threshold),
        "ood_scaler": ood_scaler,
        "class_centroids": class_centroids,
        "centroid_limits": centroid_limits,
        "metrics": metrics_payload,
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    _save_confusion_matrix_plot(cm, classes, cm_plot_path, title=f"SignVoice AI — {title} Confusion Matrix")
    print(f"Saved model -> {model_path}")
    print(f"Saved confusion plot -> {cm_plot_path}")
    return metrics_payload


def train_and_evaluate(
    dataset_path: Path = DATASET_PATH,
    dual_dataset_path: Path = DUAL_DATASET_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    dual_model_path: Path = DEFAULT_DUAL_MODEL_PATH,
    test_size: float = 0.2,
    confidence_threshold: float = 0.45,
    dual_confidence_threshold: float = 0.50,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train and evaluate both single-hand and double-hand sign models."""
    if not dataset_path.exists() or not dual_dataset_path.exists():
        print("Generating missing single-hand and/or double-hand reference datasets...")
        generate_base_dataset(output_path=dataset_path, dual_output_path=dual_dataset_path, seed=random_state)

    single_metrics = _train_single_task(
        title="Single-Hand (31 Signs)",
        dataset_path=dataset_path,
        feature_columns=LANDMARK_COLUMNS,
        feature_fn=extract_feature_matrix,
        ood_shape_fn=extract_ood_shape_features,
        model_path=model_path,
        cm_plot_path=CONFUSION_MATRIX_PNG,
        confidence_threshold=confidence_threshold,
        test_size=test_size,
        random_state=random_state,
    )

    dual_metrics = _train_single_task(
        title="Double-Hand (8 Signs)",
        dataset_path=dual_dataset_path,
        feature_columns=DUAL_LANDMARK_COLUMNS,
        feature_fn=extract_dual_feature_matrix,
        ood_shape_fn=extract_dual_ood_features,
        model_path=dual_model_path,
        cm_plot_path=DUAL_CONFUSION_MATRIX_PNG,
        confidence_threshold=dual_confidence_threshold,
        test_size=test_size,
        random_state=random_state,
    )

    combined_report = {
        "single_hand": single_metrics,
        "double_hand": dual_metrics,
    }
    with open(METRICS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(combined_report, f, indent=2)
    print(f"\nSaved combined metrics report -> {METRICS_JSON_PATH}")
    return combined_report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate SignVoice AI single- & double-hand classifiers.")
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH, help="Path to single-hand CSV dataset.")
    parser.add_argument("--dual-dataset", type=Path, default=DUAL_DATASET_PATH, help="Path to double-hand CSV dataset.")
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL_PATH, help="Path to save single-hand .joblib.")
    parser.add_argument("--dual-output", type=Path, default=DEFAULT_DUAL_MODEL_PATH, help="Path to save dual-hand .joblib.")
    parser.add_argument("--threshold", type=float, default=0.45, help="Single-hand unknown confidence threshold.")
    parser.add_argument("--dual-threshold", type=float, default=0.50, help="Double-hand unknown confidence threshold.")
    args = parser.parse_args()

    train_and_evaluate(
        dataset_path=args.dataset,
        dual_dataset_path=args.dual_dataset,
        model_path=args.output,
        dual_model_path=args.dual_output,
        confidence_threshold=args.threshold,
        dual_confidence_threshold=args.dual_threshold,
    )
