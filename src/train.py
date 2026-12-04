"""Train and evaluate the credit card fraud detection model.

Usage:
    python train_model.py
    python train_model.py --data path/to/creditcard.csv --model path/to/bundle.joblib
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.schema import DEFAULT_THRESHOLD, FEATURE_NAMES, SCALED_FEATURES

TARGET = "Class"
RANDOM_STATE = 42


def _base_dir() -> Path:
    """Project root, or the working directory when run without this file."""
    try:
        return Path(__file__).resolve().parents[1]
    except NameError:
        return Path.cwd()


def _find_data_file(user_path: str | None) -> Path:
    if user_path:
        path = Path(user_path).expanduser()
        if path.is_file():
            return path
        raise FileNotFoundError(f"Dataset not found at {path}")

    base = _base_dir()
    candidates = [
        base / "data" / "creditcard.csv",
        base.parent / "data" / "creditcard.csv",
        base / "creditcard.csv",
        Path.cwd() / "data" / "creditcard.csv",
        Path.cwd() / "creditcard.csv",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    searched = "\n  ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        "creditcard.csv not found. Download it from Kaggle or pass --data.\n"
        f"Searched:\n  {searched}"
    )


def _validate_dataset(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    if TARGET not in data.columns:
        raise ValueError(f"Dataset is missing the '{TARGET}' column.")

    missing_features = [name for name in FEATURE_NAMES if name not in data.columns]
    if missing_features:
        raise ValueError(
            "Dataset is missing required model columns: "
            f"{', '.join(missing_features)}."
        )

    features = (
        data.loc[:, FEATURE_NAMES]
        .apply(pd.to_numeric, errors="raise")
        .astype("float64")
    )
    labels = pd.to_numeric(data[TARGET], errors="raise")

    if features.isna().any().any() or labels.isna().any():
        raise ValueError("Dataset contains missing feature or Class values.")
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Dataset contains non-finite feature values.")
    if not labels.isin([0, 1]).all():
        raise ValueError("Class must contain only 0 (legitimate) and 1 (fraud).")
    if labels.nunique() != 2:
        raise ValueError("Training requires examples from both classes.")

    return features, labels.astype("int8")


def _scale_features(
    features: pd.DataFrame, scaler: StandardScaler, columns: list[str]
) -> pd.DataFrame:
    transformed = features.copy()
    if columns:
        transformed[columns] = scaler.transform(features[columns])
    return transformed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=None, help="Path to creditcard.csv")
    parser.add_argument(
        "--model",
        default=str(_base_dir() / "models" / "fraud_model_bundle.joblib"),
        help="Where to save the model bundle",
    )
    # parse_known_args avoids crashes when run inside Jupyter/Colab
    args, _ = parser.parse_known_args()

    data_path = _find_data_file(args.data)
    model_path = Path(args.model)

    print(f"Loading {data_path}")
    data = pd.read_csv(data_path)
    features, labels = _validate_dataset(data)
    feature_names = list(FEATURE_NAMES)
    scaled_cols = list(SCALED_FEATURES)

    # Keep the test split untouched while fitting and validating the model.
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.20, random_state=RANDOM_STATE, stratify=labels
    )
    x_fit, x_val, y_fit, y_val = train_test_split(
        x_train, y_train, test_size=0.25, random_state=RANDOM_STATE, stratify=y_train
    )

    scaler = StandardScaler()
    scaler.fit(x_fit[scaled_cols])
    x_fit_s = _scale_features(x_fit, scaler, scaled_cols)
    x_val_s = _scale_features(x_val, scaler, scaled_cols)
    x_test_s = _scale_features(x_test, scaler, scaled_cols)

    positive_count = int(y_fit.sum())
    negative_count = int(len(y_fit) - positive_count)
    if positive_count == 0:
        raise ValueError("Training split has no fraud examples.")

    model = XGBClassifier(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        scale_pos_weight=negative_count / positive_count,
        eval_metric="aucpr",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist",
    )
    model.fit(x_fit_s, y_fit, eval_set=[(x_val_s, y_val)], verbose=False)

    threshold = DEFAULT_THRESHOLD

    test_prob = model.predict_proba(x_test_s)[:, 1]
    test_pred = (test_prob >= threshold).astype("int8")

    print(f"Decision threshold: {threshold:.4f}")
    print(f"Test PR AUC (average precision): {average_precision_score(y_test, test_prob):.6f}")
    print(f"Test precision: {precision_score(y_test, test_pred, zero_division=0):.6f}")
    print(f"Test recall:    {recall_score(y_test, test_pred, zero_division=0):.6f}")
    print(f"Test F1-score:  {f1_score(y_test, test_pred, zero_division=0):.6f}")
    print("Test confusion matrix (rows=true, columns=predicted; labels [0, 1]):")
    print(confusion_matrix(y_test, test_pred, labels=[0, 1]))

    model_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "schema_version": 3,
        "model": model,
        "scaler": scaler,
        "feature_names": feature_names,
        "scaled_features": scaled_cols,
        "threshold": threshold,
    }
    joblib.dump(bundle, model_path)
    print(f"Saved model bundle to {model_path}")


if __name__ == "__main__":
    main()
