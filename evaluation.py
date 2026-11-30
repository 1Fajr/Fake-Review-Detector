"""Evaluate the saved LR and SVM classifiers on their shared TF-IDF test data.

Run from the project terminal: python evaluation.py
No training, splitting, or TF-IDF fitting is performed here.
"""

import hashlib
import json
import logging
import platform
import warnings
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

try:
    import config
except ModuleNotFoundError as exc:
    if exc.name != "config":
        raise
    config = None

PROJECT_DIR = Path(__file__).resolve().parent
LABELS = ["CG", "OR"]
MODEL_FILES = {
    "Logistic Regression": "lr_model.pkl",
    "SVM": "svm_model.pkl",
}
EVALUATION_NOTE = (
    "The saved test split was already used in train_model.py to select the "
    "best model. These scores describe that comparison split; they are not "
    "an independent final evaluation of the selected model."
)


def project_path(path) -> Path:
    """Resolve relative paths from the project, rather than the terminal folder."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_DIR / path


def validate_labels(values, name="labels") -> np.ndarray:
    """Reject missing, empty, multidimensional, or unexpected class labels."""
    values = np.asarray(values)
    if values.ndim != 1 or values.size == 0:
        raise ValueError(f"{name} must be a nonempty one-dimensional sequence.")
    if pd.isna(values).any() or not np.isin(values, LABELS).all():
        raise ValueError(f"{name} must contain only CG and OR, without missing values.")
    return values


def load_test_data(model_dir):
    """Read the already transformed test matrix and retain saved row indexes."""
    data = joblib.load(Path(model_dir) / "test_data.pkl")
    if not isinstance(data, dict) or not {"X_test", "y_test"}.issubset(data):
        raise ValueError("test_data.pkl must contain X_test and y_test.")
    X_test = data["X_test"]
    y_test = validate_labels(data["y_test"], "y_test")
    if getattr(X_test, "ndim", None) != 2 or X_test.shape[1] == 0:
        raise ValueError("X_test must be a two-dimensional feature matrix.")
    if X_test.shape[0] != len(y_test):
        raise ValueError("X_test and y_test must have the same number of rows.")
    if set(y_test) != set(LABELS):
        raise ValueError("The comparison test set must include both CG and OR.")
    values = X_test.data if issparse(X_test) else np.asarray(X_test)
    if not np.issubdtype(values.dtype, np.number) or not np.isfinite(values).all():
        raise ValueError("X_test must contain finite numeric features.")
    original_index = (
        data["y_test"].index.tolist()
        if isinstance(data["y_test"], pd.Series)
        else list(range(len(y_test)))
    )
    return X_test, y_test, original_index


def calculate_metrics(y_true, y_pred) -> dict:
    """Calculate accuracy and explicitly named macro/weighted P, R, and F1."""
    y_true = validate_labels(y_true, "y_true")
    y_pred = validate_labels(y_pred, "y_pred")
    if len(y_true) != len(y_pred):
        raise ValueError("Actual and predicted labels must have equal lengths.")
    metrics = {"accuracy": float(accuracy_score(y_true, y_pred))}
    for average in ("macro", "weighted"):
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=LABELS, average=average, zero_division=0
        )
        metrics.update({
            f"precision_{average}": float(precision),
            f"recall_{average}": float(recall),
            f"f1_{average}": float(f1),
        })
    return metrics


def evaluate_model(model_path, X_test, y_test) -> dict:
    """Load one fitted classifier and predict directly on the TF-IDF matrix."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        model = joblib.load(model_path)
    classes = validate_labels(getattr(model, "classes_", []), "model classes")
    if set(classes) != set(LABELS):
        raise ValueError(f"{model_path}: expected both CG and OR model classes.")
    if getattr(model, "n_features_in_", None) != X_test.shape[1]:
        raise ValueError(f"{model_path}: model and test feature counts differ.")
    predictions = model.predict(X_test)
    metrics = calculate_metrics(y_test, predictions)
    return {
        "predictions": np.asarray(predictions),
        "metrics": metrics,
        "matrix": confusion_matrix(y_test, predictions, labels=LABELS),
        "report": classification_report(
            y_test, predictions, labels=LABELS, output_dict=True, zero_division=0
        ),
    }


def save_confusion_matrix(matrix, model_name, output_path) -> None:
    """Use a fixed class order: rows are actual, columns are predicted."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(matrix, display_labels=LABELS).plot(
        ax=ax, cmap="Blues", values_format="d", colorbar=False
    )
    ax.set(title=f"{model_name} - Confusion Matrix",
           xlabel="Predicted label", ylabel="Actual label")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_comparison_chart(summary, output_path) -> None:
    """Compare accuracy and weighted metrics on a common zero-to-one scale."""
    columns = ["accuracy", "precision_weighted", "recall_weighted", "f1_weighted"]
    chart = summary.set_index("model")[columns].copy()
    chart.columns = ["Accuracy", "Precision (weighted)", "Recall (weighted)", "F1 (weighted)"]
    ax = chart.plot.bar(
        figsize=(10, 5), rot=0, ylim=(0, 1),
        color=["#2563eb", "#0d9488", "#d97706", "#7c3aed"],
    )
    ax.set(title="Model comparison on the saved test split", xlabel="", ylabel="Score")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    ax.figure.tight_layout()
    ax.figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(ax.figure)


def evaluate_models(model_dir=None, output_dir=None) -> pd.DataFrame:
    """Evaluate both models and export metrics, predictions, plots, and metadata."""
    model_dir = project_path(model_dir or getattr(config, "MODEL_DIR", None) or "models")
    output_dir = project_path(
        output_dir or getattr(config, "EVALUATION_OUTPUT_DIR", None) or "reports/evaluation"
    )
    X_test, y_test, original_index = load_test_data(model_dir)
    results = {
        name: evaluate_model(model_dir / filename, X_test, y_test)
        for name, filename in MODEL_FILES.items()
    }
    summary = pd.DataFrame([
        {"model": name, **result["metrics"]} for name, result in results.items()
    ])
    predictions = pd.DataFrame({
        "sample_position": np.arange(len(y_test)),
        "original_index": original_index,
        "actual_label": y_test,
    })
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, result in results.items():
        prefix = "lr" if name == "Logistic Regression" else "svm"
        predictions[f"{prefix}_prediction"] = result["predictions"]
        predictions[f"{prefix}_correct"] = result["predictions"] == y_test
        report = pd.DataFrame.from_dict(
            {key: value for key, value in result["report"].items() if isinstance(value, dict)},
            orient="index",
        )
        report["support"] = report["support"].astype(int)
        report.to_csv(output_dir / f"{prefix}_classification_report.csv", index_label="class")
        pd.DataFrame(result["matrix"], index=LABELS, columns=LABELS).to_csv(
            output_dir / f"{prefix}_confusion_matrix.csv", index_label="actual / predicted"
        )
        save_confusion_matrix(result["matrix"], name, output_dir / f"{prefix}_confusion_matrix.png")
        logging.info("%s evaluated on %s test reviews.", name, len(y_test))
    summary.to_csv(output_dir / "model_comparison.csv", index=False)
    predictions.to_csv(output_dir / "test_predictions.csv", index=False)
    save_comparison_chart(summary, output_dir / "model_comparison.png")

    artifact_hashes = {}
    for filename in ("test_data.pkl", *MODEL_FILES.values()):
        with (model_dir / filename).open("rb") as handle:
            artifact_hashes[filename] = hashlib.file_digest(handle, "sha256").hexdigest()
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_samples": len(y_test),
        "features": int(X_test.shape[1]),
        "class_order": LABELS,
        "class_counts": {label: int(np.sum(y_test == label)) for label in LABELS},
        "zero_division_policy": 0,
        "evaluation_note": EVALUATION_NOTE,
        "artifact_assumption": "Both classifiers and the test matrix come from the same training run.",
        "prediction_rows": "sample_position is zero-based; original_index is the saved target index.",
        "review_text": "Raw review text is not included in the exported predictions.",
        "artifact_sha256": artifact_hashes,
        "python_version": platform.python_version(),
        "package_versions": {
            package: version(package)
            for package in ("scikit-learn", "numpy", "scipy", "pandas", "joblib", "matplotlib")
        },
    }
    (output_dir / "evaluation_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    logging.info("Evaluation scope: %s", EVALUATION_NOTE)
    logging.info("Results saved in %s", output_dir)
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        summary = evaluate_models()
    except Exception:
        logging.exception("Evaluation failed.")
        raise SystemExit(1)
    shown = ["model", "accuracy", "precision_weighted", "recall_weighted", "f1_weighted"]
    print("\nMODEL COMPARISON (scores range from 0 to 1)")
    print(summary[shown].to_string(index=False, float_format="{:.4f}".format))


if __name__ == "__main__":
    main()
