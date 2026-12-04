"""Streamlit interface for interactive credit card fraud scoring."""

from pathlib import Path

import pandas as pd
import streamlit as st
from packaging.version import Version

from src.predict import (
    ALERT_COLUMN,
    DEFAULT_BUNDLE_PATH,
    PROBABILITY_COLUMN,
    THRESHOLD_COLUMN,
    load_bundle,
    score_transactions,
)
from src.schema import FEATURE_NAMES


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "creditcard.csv"

# Newer Streamlit uses width="stretch"; older versions use use_container_width=True.
if Version(st.__version__) >= Version("1.50.0"):
    STRETCH = {"width": "stretch"}
else:
    STRETCH = {"use_container_width": True}


@st.cache_data(show_spinner="Loading dataset...")
def load_examples(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


st.set_page_config(page_title="Credit Card Fraud Detection", layout="wide")
st.title("Credit Card Transaction Fraud Detection")
st.write(
    "Score transaction rows with the trained XGBoost model. Fraud probabilities are "
    "model estimates, not guarantees."
)

try:
    bundle = load_bundle(DEFAULT_BUNDLE_PATH)
except (FileNotFoundError, ValueError, RuntimeError, TypeError) as error:
    st.error(str(error))
    st.info("Train the model first: `python -m src.train`.")
    st.stop()

threshold = float(bundle["threshold"])
st.caption(f"Alert threshold: **{threshold:.6f}**")

manual_tab, sample_tab, upload_tab = st.tabs(
    ["Enter a transaction", "Try a dataset example", "Upload a CSV"]
)

with manual_tab:
    st.subheader("Analyze one transaction")
    st.warning(
        "Enter Time and Amount. V1–V28 will be copied from a random transaction "
        "in the local dataset; its Class label is not used as a model input."
    )

    with st.form("manual_transaction_form"):
        time_col, amount_col = st.columns(2)
        with time_col:
            transaction_time = st.number_input(
                "Time (seconds)",
                min_value=0.0,
                value=0.0,
                step=1.0,
                format="%.2f",
            )
        with amount_col:
            transaction_amount = st.number_input(
                "Amount",
                min_value=0.0,
                value=0.0,
                step=1.0,
                format="%.2f",
            )

        analyze_transaction = st.form_submit_button(
            "Analyze transaction", type="primary", **STRETCH
        )

    if analyze_transaction:
        if not DATA_PATH.is_file():
            st.error(f"Dataset not found at {DATA_PATH}. Add the Kaggle CSV to enable scoring.")
        else:
            try:
                examples = load_examples(str(DATA_PATH))
                pca_feature_names = FEATURE_NAMES[1:-1]
                missing_features = [
                    name for name in pca_feature_names if name not in examples.columns
                ]
                if missing_features:
                    raise ValueError(
                        "Dataset is missing PCA columns: "
                        f"{', '.join(missing_features)}."
                    )
                if examples.empty:
                    raise ValueError("Dataset CSV has no transaction rows.")

                sampled_pca_values = examples.loc[:, pca_feature_names].sample(n=1).iloc[0]
                input_values = {
                    "Time": transaction_time,
                    **sampled_pca_values.to_dict(),
                    "Amount": transaction_amount,
                }
                transaction = pd.DataFrame(
                    [{name: input_values[name] for name in bundle["feature_names"]}],
                    columns=bundle["feature_names"],
                )
                scored_transaction = score_transactions(transaction, bundle)
                probability = float(scored_transaction[PROBABILITY_COLUMN].iloc[0])
                is_alert = bool(scored_transaction[ALERT_COLUMN].iloc[0])

                probability_col, status_col, threshold_col = st.columns(3)
                probability_col.metric("Fraud probability", f"{probability:.2%}")
                status_col.metric("Alert status", "FRAUD ALERT" if is_alert else "No alert")
                threshold_col.metric("Decision threshold", f"{threshold:.2%}")
                st.progress(min(max(probability, 0.0), 1.0))

                if is_alert:
                    st.error("This transaction meets or exceeds the fraud alert threshold.")
                else:
                    st.success("This transaction is below the fraud alert threshold.")

                with st.expander("View submitted transaction values"):
                    st.dataframe(transaction, **STRETCH)
            except (pd.errors.EmptyDataError, pd.errors.ParserError) as error:
                st.error(f"Could not read the dataset CSV: {error}")
            except ValueError as error:
                st.error(f"Could not score this transaction: {error}")

with sample_tab:
    st.write(
        "Load a random legitimate (Class 0) or fraud (Class 1) example from "
        "`data/creditcard.csv`. The Class label is shown for context and is not "
        "used as a model input."
    )
    legitimate_col, fraud_col = st.columns(2)
    with legitimate_col:
        load_legitimate = st.button(
            "Load legitimate example",
            type="primary",
            key="load_legitimate_example",
            **STRETCH,
        )
    with fraud_col:
        load_fraud = st.button(
            "Load fraud example",
            type="primary",
            key="load_fraud_example",
            **STRETCH,
        )

    selected_class = 0 if load_legitimate else 1 if load_fraud else None
    if selected_class is not None:
        if not DATA_PATH.is_file():
            st.error(f"Dataset not found at {DATA_PATH}. Add the Kaggle CSV to enable examples.")
        else:
            try:
                examples = load_examples(str(DATA_PATH))
            except (pd.errors.EmptyDataError, pd.errors.ParserError) as error:
                st.error(f"Could not read the dataset CSV: {error}")
            else:
                class_rows = examples.loc[examples["Class"] == selected_class]
                if class_rows.empty:
                    label = "legitimate" if selected_class == 0 else "fraud"
                    st.error(f"No {label} (Class {selected_class}) examples found in the dataset.")
                else:
                    sample = class_rows.sample(n=1).copy()
                    known_class = int(sample.pop("Class").iloc[0])
                    try:
                        scored_sample = score_transactions(sample, bundle)
                        label = "Legitimate" if known_class == 0 else "Fraud"
                        st.write(f"Dataset label: **Class {known_class}** ({label})")
                        st.dataframe(scored_sample, **STRETCH)
                    except ValueError as error:
                        st.error(str(error))

with upload_tab:
    st.write(
        "Upload a CSV containing `Time`, `V1`–`V28`, and `Amount`. The optional "
        "`Class` column is retained in the output but is not a model input."
    )
    uploaded_file = st.file_uploader("Transaction CSV", type="csv")
    if uploaded_file is not None:
        try:
            transactions = pd.read_csv(uploaded_file)
            scored = score_transactions(transactions, bundle)
            alert_count = int(scored[ALERT_COLUMN].sum())
            fraud_rate = float(scored[ALERT_COLUMN].mean()) if len(scored) else 0.0
            metric_col1, metric_col2, metric_col3 = st.columns(3)
            metric_col1.metric("Transactions scored", f"{len(scored):,}")
            metric_col2.metric("Fraud alerts", f"{alert_count:,}")
            metric_col3.metric("Alert rate", f"{fraud_rate:.2%}")
            st.dataframe(scored, **STRETCH)
            st.download_button(
                "Download scored CSV",
                data=scored.to_csv(index=False).encode("utf-8"),
                file_name=f"{Path(uploaded_file.name).stem}_scored.csv",
                mime="text/csv",
            )
            st.caption(
                f"Each row includes `{PROBABILITY_COLUMN}`, `{THRESHOLD_COLUMN}`, "
                f"and `{ALERT_COLUMN}`."
            )
        except (ValueError, KeyError, pd.errors.EmptyDataError, pd.errors.ParserError) as error:
            st.error(f"Could not score this CSV: {error}")
