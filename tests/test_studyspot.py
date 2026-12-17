"""
Automated verification tests for StudySpot AI.

Covers:
- Real UCI dataset audit and binary target conversion
- Strict chronological date-based train/test split (no overlap)
- Zero target leakage in feature sets
- Baseline and 4-model comparison sanity checks
- Missing/invalid input error handling
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from model import (
    DATA_PATH,
    NON_FEATURE_COLUMNS,
    TEST_DATE,
    load_dataset,
    predict_single_record,
    split_by_date,
    train_and_evaluate_models,
)


@pytest.fixture(scope="module")
def pipeline_bundle():
    """Run the full ML pipeline once for the test module."""
    return train_and_evaluate_models(DATA_PATH)


def test_real_dataset_audit(pipeline_bundle):
    audit = pipeline_bundle["audit"]
    df = pipeline_bundle["df"]

    assert audit["total_rows"] == 10129
    assert audit["missing_values"] == 0
    assert audit["duplicate_rows"] == 0
    assert set(df["Occupied"].unique()) == {0, 1}
    # Verify binary mapping: 0 -> 0, >=1 -> 1
    assert (df.loc[df["Room_Occupancy_Count"] == 0, "Occupied"] == 0).all()
    assert (df.loc[df["Room_Occupancy_Count"] >= 1, "Occupied"] == 1).all()


def test_chronological_split_no_overlap(pipeline_bundle):
    train_df = pipeline_bundle["train_df"]
    test_df = pipeline_bundle["test_df"]
    excluded_df = pipeline_bundle["excluded_df"]

    assert len(train_df) == 8084
    assert len(test_df) == 997
    assert len(excluded_df) == 1048

    train_dates = set(train_df["Date"].unique())
    test_dates = set(test_df["Date"].unique())
    excluded_dates = set(excluded_df["Date"].unique())

    assert train_dates.isdisjoint(test_dates)
    assert train_dates.isdisjoint(excluded_dates)
    assert test_dates == {TEST_DATE}
    assert excluded_dates == {"2018/01/11"}
    # Jan 10 contains both Empty and Occupied; Jan 11 is single-class Empty
    assert set(test_df["Occupied"].unique()) == {0, 1}
    assert set(excluded_df["Occupied"].unique()) == {0}


def test_no_target_leakage_in_features(pipeline_bundle):
    feature_sets = pipeline_bundle["feature_sets"]
    for group_name, cols in feature_sets.items():
        for forbidden in NON_FEATURE_COLUMNS:
            assert forbidden not in cols, f"Leakage column '{forbidden}' found in '{group_name}'"
        assert "Room_Occupancy_Count" not in cols

    assert feature_sets["light_only"] == ["S1_Light"]
    assert all("light" not in col.lower() for col in feature_sets["no_light"])
    assert len(feature_sets["all_sensors"]) == 16


def test_four_model_comparison_metrics(pipeline_bundle):
    models = pipeline_bundle["models"]
    results_df = pipeline_bundle["results_df"]

    assert list(results_df["Code"]) == ["A", "B", "C", "D"]

    # Baseline predicts majority class only -> zero recall on Occupied
    m_a = models["A"]["metrics"]
    m_b = models["B"]["metrics"]
    m_c = models["C"]["metrics"]
    m_d = models["D"]["metrics"]

    assert m_a["recall"] == pytest.approx(0.0)
    assert m_a["f1_score"] == pytest.approx(0.0)
    assert m_a["balanced_accuracy"] == pytest.approx(0.5)

    # All Decision Tree models outperform the baseline on balanced accuracy & F1
    for m in (m_b, m_c, m_d):
        assert m["balanced_accuracy"] > m_a["balanced_accuracy"]
        assert m["f1_score"] > m_a["f1_score"]

    # Confusion matrices sum to exact test set size (997)
    for code in ("A", "B", "C", "D"):
        cm = models[code]["metrics"]["confusion_matrix"]
        assert int(cm.sum()) == 997

    # Honest finding: Model C (No Light) outperforms Model D (All Sensors) on Jan 10 (54.46% -> 96.68% F1)
    assert m_d["accuracy"] == pytest.approx(0.815446, abs=1e-4)
    assert m_d["f1_score"] == pytest.approx(0.544554, abs=1e-4)
    assert m_c["accuracy"] == pytest.approx(0.979940, abs=1e-4)
    assert m_c["f1_score"] == pytest.approx(0.966777, abs=1e-4)
    assert m_c["f1_score"] > m_d["f1_score"]


def test_single_record_prediction_and_path(pipeline_bundle):
    test_df = pipeline_bundle["test_df"]
    main_entry = pipeline_bundle["models"]["D"]
    nolight_entry = pipeline_bundle["models"]["C"]
    clf = main_entry["estimator"]
    features = main_entry["features"]

    # Row 1 (Reading #2, 15:26:19): low S1_Light (10 Lux) -> D predicts Empty, C predicts Occupied
    r_low = test_df.iloc[1]
    res_d_low = predict_single_record(clf, features, r_low)
    res_c_low = predict_single_record(nolight_entry["estimator"], nolight_entry["features"], r_low)
    assert res_d_low["prediction"] == 0
    assert res_c_low["prediction"] == 1

    # Row 200 (17:09:27) has S1_Light > 92 -> Predicted Occupied, Actual Occupied
    res_occ = predict_single_record(clf, features, test_df.iloc[200])
    assert res_occ["prediction"] == 1
    assert res_occ["label"] == "Occupied"
    assert len(res_occ["path_steps"]) >= 1

    # Row 350 (18:26:33) has S1_Light = 0 -> Predicted Empty, Actual Empty
    res_emp = predict_single_record(clf, features, test_df.iloc[350])
    assert res_emp["prediction"] == 0
    assert res_emp["label"] == "Empty"
    assert len(res_emp["path_steps"]) >= 1


def test_displayed_decision_thresholds_consistent_across_all_test_rows(pipeline_bundle):
    """Regression test: every displayed threshold comparison across all 997 test rows must be true."""
    test_df = pipeline_bundle["test_df"]
    assert len(test_df) == 997

    # Specifically check Reading #2 (idx=1) for Model C: must not display misleading "0.1 V > 0.10 V"
    c_entry = pipeline_bundle["models"]["C"]
    res_r2 = predict_single_record(c_entry["estimator"], c_entry["features"], test_df.iloc[1])
    step1_text = res_r2["path_steps"][0]["text"]
    assert "0.0950" in step1_text, f"Expected 4-decimal threshold 0.0950, got: {step1_text}"
    assert "> 0.10 " not in step1_text

    pattern = re.compile(r"=\s*([-+]?\d+(?:\.\d+)?)\s*.*?([<>]=?)\s*([-+]?\d+(?:\.\d+)?)")
    for code in ("D", "C"):
        entry = pipeline_bundle["models"][code]
        clf = entry["estimator"]
        cols = entry["features"]
        for i in range(len(test_df)):
            res = predict_single_record(clf, cols, test_df.iloc[i])
            for step in res["path_steps"]:
                m = pattern.search(step["text"])
                assert m is not None, f"Could not parse step text: {step['text']}"
                disp_val = float(m.group(1))
                op = m.group(2)
                disp_thresh = float(m.group(3))
                if op == "<=":
                    assert disp_val <= disp_thresh, f"Model {code} row {i}: {step['text']}"
                elif op == ">":
                    assert disp_val > disp_thresh, f"Model {code} row {i}: {step['text']}"
                else:
                    raise AssertionError(f"Unexpected operator {op} in {step['text']}")


def test_missing_and_invalid_input_handling(pipeline_bundle, tmp_path):
    # 1. Missing CSV file
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "does_not_exist.csv")

    # 2. CSV missing required columns
    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"Date": ["2018/01/10"], "S1_Light": [100]}).to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        load_dataset(bad_csv)

    # 3. Single-record prediction with missing feature, NaN, or non-numeric string
    main_entry = pipeline_bundle["models"]["D"]
    clf = main_entry["estimator"]
    features = main_entry["features"]
    valid_row = pipeline_bundle["test_df"].iloc[0][features].to_dict()

    missing_row = dict(valid_row)
    del missing_row["S1_Light"]
    with pytest.raises(ValueError, match="Missing required sensor features"):
        predict_single_record(clf, features, missing_row)

    nan_row = dict(valid_row)
    nan_row["S5_CO2"] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        predict_single_record(clf, features, nan_row)

    str_row = dict(valid_row)
    str_row["S1_Temp"] = "not-a-number"
    with pytest.raises(ValueError, match="Non-numeric"):
        predict_single_record(clf, features, str_row)
