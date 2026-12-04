"""Score transaction CSV files with a trained fraud model bundle.

Usage:
    python src/predict.py --input data.csv
    python src/predict.py --input data.csv --output out.csv --bundle models/fraud_model_bundle.joblib
"""

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.schema import FEATURE_NAMES, SCALED_FEATURES

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUNDLE_PATH = PROJECT_ROOT / "models" / "fraud_model_bundle.joblib"

PROBABILITY_COLUMN = "fraud_probability"
ALERT_COLUMN = "fraud_alert"
THRESHOLD_COLUMN = "decision_threshold"
REQUIRED_BUNDLE_KEYS = {"model", "scaler", "feature_names", "scaled_features", "threshold"}


def load_bundle(bundle_path: Path = DEFAULT_BUNDLE_PATH) -> dict:
    bundle_path = Path(bundle_path)
    if not bundle_path.is_file():
        raise FileNotFoundError(
            f"Model bundle not found at {bundle_path}. "
            "Train first (`python -m src.train`) or pass --bundle <path>."
        )

    try:
        bundle = joblib.load(bundle_path)
    except Exception as exc:  # version mismatch, missing module, corrupt file
        raise RuntimeError(
            f"Could not load bundle {bundle_path}: {type(exc).__name__}: {exc}\n"
            "If this is a scikit-learn/pandas version problem, install the same "
            "versions used for training or retrain the model."
        ) from exc

    if not isinstance(bundle, dict):
        raise TypeError(f"Bundle must be a dict, got {type(bundle).__name__}.")

    missing_keys = REQUIRED_BUNDLE_KEYS.difference(bundle)
    if missing_keys:
        raise ValueError(
            f"Model bundle is missing keys: {', '.join(sorted(missing_keys))}. "
            f"Found keys: {', '.join(sorted(bundle))}"
        )
    if bundle.get("schema_version") != 3:
        raise ValueError(
            "Model bundle uses an outdated feature schema. Retrain it with "
            "`python -m src.train` to use Time, V1–V28, and Amount."
        )
    if tuple(bundle["feature_names"]) != FEATURE_NAMES:
        raise ValueError(
            "Model bundle feature names or order do not match the required "
            "Time, V1–V28, Amount schema. Retrain the model."
        )
    if tuple(bundle["scaled_features"]) != SCALED_FEATURES:
        raise ValueError("Model bundle scaler does not match the required input schema.")
    if getattr(bundle["model"], "n_features_in_", None) != len(FEATURE_NAMES):
        raise ValueError("Model bundle was not trained with all 30 required features.")
    if getattr(bundle["scaler"], "n_features_in_", None) != len(SCALED_FEATURES):
        raise ValueError("Model bundle scaler was not fitted on all 30 required features.")
    threshold = float(bundle["threshold"])
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError(f"Model bundle has an invalid decision threshold: {threshold}.")
    return bundle


def _prepare_features(data: pd.DataFrame, feature_names: list) -> pd.DataFrame:
    missing = [name for name in feature_names if name not in data.columns]
    if missing:
        raise ValueError(
            f"Input CSV is missing required columns: {', '.join(map(str, missing))}"
        )

    raw = data.loc[:, feature_names]

    # Convert to numeric, but report exactly which columns are the problem.
    features = raw.apply(pd.to_numeric, errors="coerce")
    newly_nan = features.isna() & raw.notna()
    if newly_nan.any().any():
        bad_cols = newly_nan.columns[newly_nan.any()].tolist()
        first_rows = {c: raw.index[newly_nan[c]][:3].tolist() for c in bad_cols}
        raise ValueError(
            f"Non-numeric values found in columns {bad_cols} "
            f"(example row indexes: {first_rows})."
        )

    features = features.astype("float64")

    nan_cols = features.columns[features.isna().any()].tolist()
    if nan_cols:
        raise ValueError(f"Missing (empty/NaN) values in columns: {nan_cols}")

    inf_mask = ~np.isfinite(features.to_numpy())
    if inf_mask.any():
        inf_cols = features.columns[inf_mask.any(axis=0)].tolist()
        raise ValueError(f"Infinite values found in columns: {inf_cols}")

    return features


def score_transactions(data: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    data = data.copy()
    data.columns = [str(c).strip() for c in data.columns]
    if data.columns.duplicated().any():
        duplicates = data.columns[data.columns.duplicated()].tolist()
        raise ValueError(f"Input has duplicate column names after trimming: {duplicates}")

    feature_names = list(bundle["feature_names"])
    scaled_features = list(bundle["scaled_features"])

    features = _prepare_features(data, feature_names)
    features.loc[:, scaled_features] = bundle["scaler"].transform(
        features.loc[:, scaled_features]
    )

    probabilities = bundle["model"].predict_proba(features)[:, 1]
    threshold = float(bundle["threshold"])
    if (
        not np.isfinite(probabilities).all()
        or ((probabilities < 0) | (probabilities > 1)).any()
    ):
        raise ValueError("Model returned invalid fraud probabilities.")

    result = data.copy()
    result[PROBABILITY_COLUMN] = probabilities
    result[ALERT_COLUMN] = probabilities >= threshold
    result[THRESHOLD_COLUMN] = threshold
    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score transaction rows and add fraud probabilities and alerts."
    )
    parser.add_argument("--input", required=True, type=Path, help="Input transaction CSV.")
    parser.add_argument(
        "--output",
        type=Path,
        help="Output CSV path (default: <input-name>_scored.csv).",
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        default=DEFAULT_BUNDLE_PATH,
        help=f"Model bundle path (default: {DEFAULT_BUNDLE_PATH}).",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()

    try:
        if not args.input.is_file():
            raise FileNotFoundError(f"Input CSV not found: {args.input}")

        bundle = load_bundle(args.bundle)
        transactions = pd.read_csv(args.input)
        if transactions.empty:
            raise ValueError("Input CSV has no rows.")

        scored = score_transactions(transactions, bundle)

        output_path = args.output or args.input.with_name(f"{args.input.stem}_scored.csv")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        scored.to_csv(output_path, index=False)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print(f"Scored {len(scored)} transactions; output written to {output_path}")
    print(
        f"Fraud alerts: {int(scored[ALERT_COLUMN].sum())} "
        f"(threshold={float(bundle['threshold']):.6f})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
