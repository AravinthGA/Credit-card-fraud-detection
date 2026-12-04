# Credit Card Transaction Fraud Detection

An end-to-end, local project for training an XGBoost fraud classifier, evaluating
it on an untouched test split, scoring transaction CSV files, and exploring
predictions in Streamlit.

## Project layout

```text
.
├── .vscode/
│   ├── launch.json
│   └── settings.json
├── data/
│   └── creditcard.csv              # Download separately; not committed
├── models/
│   └── fraud_model_bundle.joblib   # Created by training; not committed
├── src/
│   ├── __init__.py
│   ├── predict.py
│   ├── schema.py
│   └── train.py
├── app.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Requirements and environment

Install Python 3.10 or later and open this folder in Visual Studio Code. Create
and activate a virtual environment from the project root.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, allow it for the current terminal with
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate again.

**Windows Command Prompt**

```bat
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

In VS Code, select the project `.venv` interpreter (`Ctrl+Shift+P` /
`Cmd+Shift+P` → **Python: Select Interpreter**). The checked-in VS Code setting
uses the Windows interpreter path; on macOS/Linux change
`python.defaultInterpreterPath` in `.vscode/settings.json` to
`${workspaceFolder}/.venv/bin/python`.

## Dataset

Download `creditcard.csv` from Kaggle's **Credit Card Fraud Detection** dataset
and place it at `data/creditcard.csv`. The CSV must contain `Time`, `V1` through
`V28`, `Amount`, and binary `Class` (`0` = legitimate, `1` = fraud). All 30
transaction features are model inputs; `Class` is only the training target. The
dataset is ignored by Git and is not included in this project.

## Train and evaluate

From the project root, with the virtual environment active:

```bash
python -m src.train
```

Training makes stratified train, validation, and untouched test splits (seed
42). `StandardScaler` is fitted only on the model-fitting subset and applied to
all 30 features in the same canonical order used for prediction. The alert
threshold remains fixed at `0.9209`; test metrics are calculated at that
threshold. XGBoost uses `scale_pos_weight` based on the training class counts
and `eval_metric="aucpr"`. The saved bundle is written to the project-root
`models/fraud_model_bundle.joblib` path used by the app.

The script prints test PR AUC (average precision), precision, recall, F1-score,
and the confusion matrix, then writes
`models/fraud_model_bundle.joblib`. The bundle contains the classifier, scaler,
ordered feature names, and validation-selected threshold.

You can also run the **Train fraud detection model** configuration from the VS
Code Run and Debug panel (F5).

## Batch prediction

Input CSVs must contain `Time`, `V1` through `V28`, and `Amount`. `Class` is
optional and is never used as a model input. Extra columns are retained in the
output. Input columns may appear in any order; features are reordered to the
model's required order before scaling and prediction.

```bash
python -m src.predict --input path/to/new_transactions.csv
```

By default, the output is written beside the input as
`new_transactions_scored.csv`. Specify an output path or another bundle with:

```bash
python -m src.predict --input path/to/new_transactions.csv --output path/to/scored.csv
python -m src.predict --input path/to/new_transactions.csv --bundle path/to/fraud_model_bundle.joblib
```

The scored CSV adds `fraud_probability`, `fraud_alert` (true when the probability
meets the tuned threshold), and `decision_threshold`.

## Streamlit app

Run from the project root:

```bash
streamlit run app.py
```

The app loads the saved bundle and provides three workflows: enter `Time` and
`Amount` for an individual transaction (the app supplies `V1`–`V28` from a
random row in the local dataset, without using its `Class` label); sample a
labeled legitimate or fraud example from the dataset; or upload a transaction
CSV. The dashboard and batch view show probability scores and threshold-based
alerts. Batch scoring also provides summary counts and a scored CSV download.
Run the **Streamlit fraud detection app** configuration from VS Code Run and
Debug to launch it under the selected `.venv` interpreter.
