"""
StudySpot AI — Machine Learning Pipeline & Evaluation Module

Trains and evaluates interpretable Decision Tree classifiers for historical
room occupancy detection using the UCI Room Occupancy Estimation dataset.

Key methodological safeguards:
1. Strict chronological date-based split (Dec 2017 train, Jan 10 2018 test).
2. Zero target leakage: Date, Time, Room_Occupancy_Count, and binary target
   are never passed to the models.
3. Honest comparison of four models on the exact same unseen test records:
   - Model A: Majority-class DummyClassifier baseline
   - Model B: Decision Tree using only S1_Light
   - Model C: Decision Tree using all suitable sensors except light sensors
   - Model D: Decision Tree using all suitable sensor features (main model)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.tree import DecisionTreeClassifier, export_text

# Relative path so the repository runs identically on any machine after cloning.
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Occupancy_Estimation.csv"

TRAIN_DATE_PREFIX = "2017/12"
TEST_DATE = "2018/01/10"
EXCLUDED_DATES = ("2018/01/11",)

TARGET_SOURCE_COLUMN = "Room_Occupancy_Count"
TARGET_COLUMN = "Occupied"
NON_FEATURE_COLUMNS = ("Date", "Time", TARGET_SOURCE_COLUMN, TARGET_COLUMN)

RANDOM_STATE = 42
MAX_TREE_DEPTH = 4

# Verified sensor metadata from the UCI Room Occupancy Estimation documentation
# (Singh et al., 2018 IEEE Globecom Workshops).
SENSOR_METADATA: dict[str, dict[str, str]] = {
    "S1_Temp": {"label": "Node 1 Temp", "group": "Temperature", "unit": "°C"},
    "S2_Temp": {"label": "Node 2 Temp", "group": "Temperature", "unit": "°C"},
    "S3_Temp": {"label": "Node 3 Temp", "group": "Temperature", "unit": "°C"},
    "S4_Temp": {"label": "Node 4 Temp", "group": "Temperature", "unit": "°C"},
    "S1_Light": {"label": "Node 1 Light", "group": "Light", "unit": "Lux"},
    "S2_Light": {"label": "Node 2 Light", "group": "Light", "unit": "Lux"},
    "S3_Light": {"label": "Node 3 Light", "group": "Light", "unit": "Lux"},
    "S4_Light": {"label": "Node 4 Light", "group": "Light", "unit": "Lux"},
    "S1_Sound": {"label": "Node 1 Sound", "group": "Sound", "unit": "V"},
    "S2_Sound": {"label": "Node 2 Sound", "group": "Sound", "unit": "V"},
    "S3_Sound": {"label": "Node 3 Sound", "group": "Sound", "unit": "V"},
    "S4_Sound": {"label": "Node 4 Sound", "group": "Sound", "unit": "V"},
    "S5_CO2": {"label": "Node 5 CO₂", "group": "CO2", "unit": "ppm"},
    "S5_CO2_Slope": {"label": "CO₂ Slope (25-pt)", "group": "CO2", "unit": "ppm/step"},
    "S6_PIR": {"label": "Node 6 Motion (PIR)", "group": "Motion", "unit": "0 / 1"},
    "S7_PIR": {"label": "Node 7 Motion (PIR)", "group": "Motion", "unit": "0 / 1"},
}

EXPECTED_SENSOR_COLUMNS = list(SENSOR_METADATA.keys())
REQUIRED_RAW_COLUMNS = ["Date", "Time", *EXPECTED_SENSOR_COLUMNS, TARGET_SOURCE_COLUMN]


def load_dataset(csv_path: str | Path = DATA_PATH) -> pd.DataFrame:
    """
    Load the UCI Occupancy Estimation CSV and create the binary occupancy target.

    Binary target definition:
    - 0 people -> 0 (Empty)
    - 1 or more people -> 1 (Occupied)
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found at '{path}'. "
            "Please place the UCI 'Occupancy_Estimation.csv' file inside the data/ folder."
        )

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Dataset file '{path}' is empty.")

    missing_cols = [col for col in REQUIRED_RAW_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    # Verify all sensor columns and target count are numeric and free of missing/infinite values.
    numeric_cols = [*EXPECTED_SENSOR_COLUMNS, TARGET_SOURCE_COLUMN]
    for col in numeric_cols:
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.isna().any() or not np.isfinite(converted.to_numpy()).all():
            raise ValueError(f"Column '{col}' contains missing, non-numeric, or infinite values.")
        df[col] = converted

    if df["Date"].isna().any() or df["Time"].isna().any():
        raise ValueError("Dataset contains missing Date or Time values.")

    df = df.copy()
    df[TARGET_COLUMN] = (df[TARGET_SOURCE_COLUMN] >= 1).astype(int)
    return df


def audit_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Return verified dataset statistics (counts, missing values, duplicates, class breakdown)."""
    date_summary = (
        df.groupby("Date", sort=True)
        .agg(
            records=(TARGET_COLUMN, "count"),
            occupied=(TARGET_COLUMN, "sum"),
            empty=(TARGET_COLUMN, lambda s: int((s == 0).sum())),
        )
        .reset_index()
    )
    date_summary["occupied_pct"] = (date_summary["occupied"] / date_summary["records"] * 100.0).round(2)

    count_dist = df[TARGET_SOURCE_COLUMN].value_counts().sort_index().to_dict()
    binary_dist = df[TARGET_COLUMN].value_counts().sort_index().to_dict()

    return {
        "total_rows": int(len(df)),
        "total_columns": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "date_summary": date_summary,
        "occupancy_count_distribution": {int(k): int(v) for k, v in count_dist.items()},
        "binary_distribution": {int(k): int(v) for k, v in binary_dist.items()},
    }


def get_feature_sets(df: pd.DataFrame) -> dict[str, list[str]]:
    """
    Build leakage-free sensor feature groups from dataset columns.

    Explicitly excludes Date, Time, Room_Occupancy_Count, and Occupied.
    """
    all_sensors = [col for col in df.columns if col not in NON_FEATURE_COLUMNS]
    if not all_sensors:
        raise ValueError("No suitable sensor feature columns found.")

    if "S1_Light" not in all_sensors:
        raise ValueError("Expected 'S1_Light' column for single-light experiment.")

    no_light = [col for col in all_sensors if "light" not in col.lower()]
    if not no_light:
        raise ValueError("No non-light sensor columns found.")

    return {
        "all_sensors": all_sensors,
        "light_only": ["S1_Light"],
        "no_light": no_light,
    }


def split_by_date(
    df: pd.DataFrame,
    train_prefix: str = TRAIN_DATE_PREFIX,
    test_date: str = TEST_DATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split the dataset strictly by calendar date to prevent time-series leakage.

    - Training: all December 2017 records (2017/12/22 – 2017/12/26)
    - Testing: unseen 2018/01/10 records (contains both Empty and Occupied)
    - Excluded: remaining dates (e.g., 2018/01/11, which is 100% Empty)
    """
    train_mask = df["Date"].astype(str).str.startswith(train_prefix)
    test_mask = df["Date"].astype(str) == test_date

    train_df = df.loc[train_mask].reset_index(drop=True)
    test_df = df.loc[test_mask].reset_index(drop=True)
    excluded_df = df.loc[~(train_mask | test_mask)].reset_index(drop=True)

    if train_df.empty:
        raise ValueError(f"Training split is empty for prefix '{train_prefix}'.")
    if test_df.empty:
        raise ValueError(f"Test split is empty for date '{test_date}'.")

    overlap = set(train_df["Date"]).intersection(set(test_df["Date"]))
    if overlap:
        raise AssertionError(f"Train/test date overlap detected: {overlap}")

    test_classes = set(test_df[TARGET_COLUMN].unique())
    if test_classes != {0, 1}:
        raise ValueError(
            f"Test date '{test_date}' must contain both classes (0 and 1); found {test_classes}."
        )

    return train_df, test_df, excluded_df


def compute_metrics(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> dict[str, Any]:
    """
    Compute binary classification metrics treating Occupied (1) as the positive class.
    Handles zero divisions cleanly.
    """
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(x) for x in cm.ravel())

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "confusion_matrix": cm,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def build_decision_tree(
    max_depth: int = MAX_TREE_DEPTH,
    random_state: int = RANDOM_STATE,
) -> DecisionTreeClassifier:
    """Create a small, reproducible, beginner-interpretable Decision Tree classifier."""
    return DecisionTreeClassifier(max_depth=max_depth, random_state=random_state)


def train_and_evaluate_models(
    csv_path: str | Path = DATA_PATH,
    max_depth: int = MAX_TREE_DEPTH,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """
    Run the full end-to-end training and honest date-based evaluation workflow.

    Fits Models A, B, C, and D strictly on December 2017 training data and
    evaluates them on the exact same unseen 2018/01/10 test records.
    """
    df = load_dataset(csv_path)
    audit = audit_dataset(df)
    train_df, test_df, excluded_df = split_by_date(df)
    feature_sets = get_feature_sets(df)

    y_train = train_df[TARGET_COLUMN].to_numpy()
    y_test = test_df[TARGET_COLUMN].to_numpy()

    specs = [
        (
            "A",
            "Model A: Majority-Class Baseline",
            DummyClassifier(strategy="most_frequent", random_state=random_state),
            feature_sets["all_sensors"],
            "Always predicts the most common training class (Empty).",
        ),
        (
            "B",
            "Model B: Decision Tree (S1_Light Only)",
            build_decision_tree(max_depth=max_depth, random_state=random_state),
            feature_sets["light_only"],
            "Uses only the Node 1 ceiling light sensor (S1_Light).",
        ),
        (
            "C",
            "Model C: Decision Tree (No Light Sensors)",
            build_decision_tree(max_depth=max_depth, random_state=random_state),
            feature_sets["no_light"],
            "Uses temperature, sound, CO2, and motion (excludes all light sensors).",
        ),
        (
            "D",
            "Model D: Decision Tree (All Sensors — Main)",
            build_decision_tree(max_depth=max_depth, random_state=random_state),
            feature_sets["all_sensors"],
            "Main interpretable model using all 16 environmental sensor features.",
        ),
    ]

    comparison_rows: list[dict[str, Any]] = []
    trained_models: dict[str, dict[str, Any]] = {}

    for code, display_name, clf, cols, description in specs:
        # Fit strictly on December 2017 training records.
        clf.fit(train_df[cols], y_train)
        y_pred = clf.predict(test_df[cols])
        metrics = compute_metrics(y_test, y_pred)

        comparison_rows.append(
            {
                "Code": code,
                "Model": display_name,
                "Features": len(cols),
                "Accuracy": metrics["accuracy"],
                "Balanced Accuracy": metrics["balanced_accuracy"],
                "Precision": metrics["precision"],
                "Recall": metrics["recall"],
                "F1-Score": metrics["f1_score"],
                "TN": metrics["tn"],
                "FP": metrics["fp"],
                "FN": metrics["fn"],
                "TP": metrics["tp"],
            }
        )

        trained_models[code] = {
            "code": code,
            "name": display_name,
            "description": description,
            "estimator": clf,
            "features": cols,
            "metrics": metrics,
            "test_predictions": y_pred,
        }

    results_df = pd.DataFrame(comparison_rows)

    # Feature importances for Model D (main) and Model C (no-light experiment).
    def _importance_df(model_code: str) -> pd.DataFrame:
        entry = trained_models[model_code]
        importances = entry["estimator"].feature_importances_
        imp_df = pd.DataFrame(
            {
                "Feature": entry["features"],
                "Label": [SENSOR_METADATA[f]["label"] for f in entry["features"]],
                "Group": [SENSOR_METADATA[f]["group"] for f in entry["features"]],
                "Importance": importances,
            }
        ).sort_values("Importance", ascending=False, kind="mergesort")
        return imp_df.reset_index(drop=True)

    main_model = trained_models["D"]["estimator"]
    main_features = trained_models["D"]["features"]

    return {
        "df": df,
        "audit": audit,
        "train_df": train_df,
        "test_df": test_df,
        "excluded_df": excluded_df,
        "feature_sets": feature_sets,
        "models": trained_models,
        "results_df": results_df,
        "feature_importance_main": _importance_df("D"),
        "feature_importance_no_light": _importance_df("C"),
        "main_tree_rules": export_text(main_model, feature_names=main_features, decimals=4),
        "no_light_tree_rules": export_text(
            trained_models["C"]["estimator"], feature_names=trained_models["C"]["features"], decimals=4
        ),
        "config": {
            "train_dates": sorted(train_df["Date"].unique().tolist()),
            "test_date": TEST_DATE,
            "excluded_dates": sorted(excluded_df["Date"].unique().tolist()),
            "max_depth": max_depth,
            "random_state": random_state,
        },
    }


def format_split_comparison(actual_val: float, threshold: float, direction: str) -> tuple[str, str]:
    """
    Format an actual sensor reading and tree split threshold without rounding contradictions.

    Uses 2 decimals only when exact (within 1e-4) and consistent with `direction`;
    otherwise uses at least 4 decimal places (escalating to 6 or 8g if needed) so the
    displayed inequality always matches the branch taken.
    """
    actual_str = f"{actual_val:g}"
    actual_num = float(actual_str)

    for decimals in (2, 4, 6):
        thresh_str = f"{threshold:.{decimals}f}"
        thresh_num = float(thresh_str)
        accurate_thresh = abs(thresh_num - threshold) < 1e-4
        consistent = (actual_num <= thresh_num) if direction == "<=" else (actual_num > thresh_num)
        if (decimals >= 4 or accurate_thresh) and consistent:
            return actual_str, thresh_str

    return f"{actual_val:.8g}", f"{threshold:.8g}"


def predict_single_record(
    model: DecisionTreeClassifier,
    feature_columns: list[str],
    record: pd.Series | dict[str, Any],
) -> dict[str, Any]:
    """
    Predict occupancy for a single sensor reading and trace its exact Decision Tree path.

    Raises ValueError on missing features, NaN/infinite values, or non-numeric inputs.
    """
    if isinstance(record, pd.Series):
        record_dict = record.to_dict()
    elif isinstance(record, dict):
        record_dict = record
    else:
        raise TypeError("record must be a pandas Series or dict.")

    missing = [col for col in feature_columns if col not in record_dict]
    if missing:
        raise ValueError(f"Missing required sensor features: {missing}")

    values: list[float] = []
    for col in feature_columns:
        raw_val = record_dict[col]
        if raw_val is None or isinstance(raw_val, bool):
            raise ValueError(f"Invalid value for '{col}': {raw_val!r}")
        try:
            num_val = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Non-numeric value for '{col}': {raw_val!r}") from exc
        if not np.isfinite(num_val):
            raise ValueError(f"Non-finite (NaN/Inf) value for '{col}': {raw_val!r}")
        values.append(num_val)

    sample_df = pd.DataFrame([values], columns=feature_columns)
    pred_int = int(model.predict(sample_df)[0])
    proba = model.predict_proba(sample_df)[0]
    confidence = float(proba[pred_int])

    # Extract the exact decision path from root to leaf for transparent explanation.
    tree = model.tree_
    node_indicator = model.decision_path(sample_df)
    node_indices = node_indicator.indices[node_indicator.indptr[0] : node_indicator.indptr[1]]

    steps: list[dict[str, Any]] = []
    for node_id in node_indices:
        # Leaf node has feature index -2 (sklearn.tree._tree.TREE_UNDEFINED).
        feature_idx = int(tree.feature[node_id])
        if feature_idx < 0:
            continue
        feat_name = feature_columns[feature_idx]
        threshold = float(tree.threshold[node_id])
        actual_val = float(sample_df.iloc[0, feature_idx])
        went_left = actual_val <= threshold
        direction = "<=" if went_left else ">"
        meta = SENSOR_METADATA.get(feat_name, {"label": feat_name, "unit": ""})
        unit = meta["unit"]
        actual_str, thresh_str = format_split_comparison(actual_val, threshold, direction)
        steps.append(
            {
                "node_id": int(node_id),
                "feature": feat_name,
                "label": meta["label"],
                "unit": unit,
                "actual_value": actual_val,
                "threshold": threshold,
                "actual_display": actual_str,
                "threshold_display": thresh_str,
                "direction": direction,
                "text": (
                    f"{feat_name} ({meta['label']}) = {actual_str} {unit} "
                    f"{direction} {thresh_str} {unit}"
                ).strip(),
            }
        )

    leaf_id = int(node_indices[-1])
    leaf_counts = [int(c) for c in tree.value[leaf_id][0] * tree.n_node_samples[leaf_id]]
    # Handle normalized or raw counts cleanly depending on sklearn version.
    raw_val_sum = float(np.sum(tree.value[leaf_id][0]))
    if np.isclose(raw_val_sum, 1.0):
        empty_count = int(round(float(tree.value[leaf_id][0][0]) * int(tree.n_node_samples[leaf_id])))
        occ_count = int(tree.n_node_samples[leaf_id]) - empty_count
    else:
        empty_count = int(round(float(tree.value[leaf_id][0][0])))
        occ_count = int(round(float(tree.value[leaf_id][0][1])))

    return {
        "prediction": pred_int,
        "label": "Occupied" if pred_int == 1 else "Empty",
        "confidence": confidence,
        "prob_empty": float(proba[0]),
        "prob_occupied": float(proba[1]),
        "path_steps": steps,
        "leaf_samples": int(tree.n_node_samples[leaf_id]),
        "leaf_empty_samples": empty_count,
        "leaf_occupied_samples": occ_count,
    }


if __name__ == "__main__":
    bundle = train_and_evaluate_models()
    print("=== Dataset Audit ===")
    print(f"Total rows: {bundle['audit']['total_rows']}, Missing: {bundle['audit']['missing_values']}, Duplicates: {bundle['audit']['duplicate_rows']}")
    print(f"Train rows (Dec 2017): {len(bundle['train_df'])}")
    print(f"Test rows (Jan 10, 2018): {len(bundle['test_df'])}")
    print(f"Excluded rows (Jan 11, 2018): {len(bundle['excluded_df'])}")
    print("\n=== Model Comparison on Unseen Test Date (2018/01/10) ===")
    print(bundle["results_df"].to_string(index=False))
    print("\n=== Main Tree Rules (Model D) ===")
    print(bundle["main_tree_rules"])
