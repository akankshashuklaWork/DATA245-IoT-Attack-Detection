"""Acceptance tests for the professor-suggested Random Forest extension."""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import FEATURES, MODELS, RESULTS, TARGET, clean_data  # noqa: E402

augmentation = importlib.import_module("06_feature_augmentation")
rf_ablation = importlib.import_module("11_random_forest_ablation")
rf_evaluation = importlib.import_module("12_random_forest_evaluation")


@pytest.fixture(scope="session")
def dataset() -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    _, clean = clean_data()
    return clean, augmentation.validate_stage4_data(clean)


@pytest.mark.parametrize("feature_set", augmentation.FEATURE_CONFIGS)
def test_random_forest_settings_are_prespecified(feature_set: str) -> None:
    pipeline = rf_ablation.build_random_forest_pipeline(feature_set)
    forest = pipeline.named_steps["classifier"]
    assert forest.n_estimators == 300
    assert forest.criterion == "gini"
    assert forest.max_features == "sqrt"
    assert forest.max_depth is None
    assert forest.min_samples_leaf == 1
    assert forest.class_weight is None
    assert forest.random_state == 42
    assert forest.n_jobs == 1
    assert set(augmentation.FEATURE_CONFIGS[feature_set]).isdisjoint({TARGET, "label"})


def test_augmented_forest_handles_unknown_and_missing_categories() -> None:
    train = pd.DataFrame(
        {
            **{feature: np.arange(20, dtype=float) for feature in FEATURES},
            "proto": ["tcp", "udp"] * 10,
            "conn_state": ["SF", "S0", "REJ", "OTH"] * 5,
        }
    )
    target = pd.Series(["normal", "mitm"] * 10)
    model = rf_ablation.build_random_forest_pipeline("F7", n_estimators=10)
    model.fit(train, target)
    future = train.iloc[:3].copy()
    future.loc[0, "proto"] = "future_protocol"
    future.loc[1, "conn_state"] = "FUTURE_STATE"
    future.loc[2, ["proto", "conn_state"]] = np.nan
    assert len(model.predict(future)) == 3
    _, metadata = augmentation.encoded_feature_metadata(model, "F7")
    assert "future_protocol" not in metadata["categories"]["proto"]
    assert "FUTURE_STATE" not in metadata["categories"]["conn_state"]


def test_importance_tables_sum_to_one_and_group_categories() -> None:
    frame = pd.DataFrame(
        {
            **{feature: np.arange(40, dtype=float) for feature in FEATURES},
            "proto": ["tcp", "udp"] * 20,
            "conn_state": ["SF", "S0", "REJ", "OTH"] * 10,
        }
    )
    labels = pd.Series(["normal", "mitm", "xss", "ransomware"] * 10)
    model = rf_ablation.build_random_forest_pipeline("F7", n_estimators=10)
    model.fit(frame, labels)
    encoded, grouped = rf_ablation.importance_tables(model, "F7")
    assert np.isclose(encoded.importance.sum(), 1.0)
    assert np.isclose(grouped.importance.sum(), 1.0)
    assert set(grouped.raw_feature) == {*FEATURES, "proto", "conn_state"}


def test_random_forest_full_outputs_trace_to_fixed_predictions(dataset) -> None:
    clean, split = dataset
    output = RESULTS / "stage5_random_forest"
    metrics = pd.read_csv(output / "random_forest_metrics.csv")
    classwise = pd.read_csv(output / "random_forest_classwise_metrics.csv")
    predictions = pd.read_csv(output / "random_forest_predictions.csv")
    assert len(metrics) == 8
    assert len(classwise) == 80
    assert len(predictions) == 8 * 24_831
    assert set(metrics.feature_set) == set(augmentation.FEATURE_CONFIGS)
    test_mitm = classwise[(classwise.split == "test") & (classwise["class"] == "mitm")]
    assert len(test_mitm) == 4
    assert test_mitm.support.eq(149).all()
    trace = rf_evaluation.verify_random_forest_results(
        predictions, metrics, classwise, clean, split
    )
    assert trace["status"] == "passed"


def test_four_forest_models_and_manifest_are_complete() -> None:
    expected = {
        f"Random_Forest_{feature_set}.joblib"
        for feature_set in augmentation.FEATURE_CONFIGS
    }
    model_dir = MODELS / "stage5_random_forest"
    assert expected == {path.name for path in model_dir.glob("*.joblib")}
    output = RESULTS / "stage5_random_forest"
    manifest = json.loads((output / "random_forest_manifest.json").read_text())
    assert manifest["test_predictions_per_frozen_configuration"] == 1
    assert manifest["selection_policy"] == "prespecified untuned forest; no test-led tuning"
    for relative, expected_hash in manifest[
        "protected_stage1_to_stage4_sha256_before_and_after"
    ].items():
        assert augmentation.sha256_file(ROOT / relative) == expected_hash


def test_three_model_comparison_and_latency_are_complete() -> None:
    output = RESULTS / "stage5_random_forest"
    comparison = pd.read_csv(output / "combined_three_model_test_comparison.csv")
    latency = pd.read_csv(output / "all_model_latency_summary.csv")
    raw = pd.read_csv(output / "all_model_latency_measurements.csv")
    assert len(comparison) == 12
    assert set(comparison.model) == {"Decision_Tree", "kNN", "Random_Forest"}
    assert comparison.groupby("model").feature_set.nunique().eq(4).all()
    assert len(latency) == 12
    assert latency.measured_repeats.ge(2).all()
    assert latency.warmup_runs.ge(1).all()
    assert len(raw) == int(latency.measured_repeats.sum())
    assert latency.median_ms_per_1000_rows.gt(0).all()


def test_random_forest_stability_has_ten_matched_seeds() -> None:
    output = RESULTS / "stage5_random_forest"
    metrics = pd.read_csv(output / "random_forest_stability_metrics.csv")
    classwise = pd.read_csv(output / "random_forest_stability_classwise_metrics.csv")
    paired = pd.read_csv(output / "random_forest_stability_paired_deltas.csv")
    assert metrics.seed.nunique() == 10
    assert len(metrics) == 10 * 4
    assert len(classwise) == 10 * 4 * 10
    assert len(paired) == len(classwise)
    assert metrics.groupby("seed").test_rows.nunique().eq(1).all()
    assert classwise.groupby(["seed", "class"]).support.nunique().eq(1).all()


def test_random_forest_figures_have_companion_data_and_source_hashes() -> None:
    figure_dir = ROOT / "figures" / "stage5_random_forest"
    provenance = json.loads((figure_dir / "chart_provenance.json").read_text())
    assert len(provenance["charts"]) == 5
    for relative, expected_hash in provenance["source_files"].items():
        assert augmentation.sha256_file(ROOT / relative) == expected_hash
    for record in provenance["charts"].values():
        image = ROOT / record["image"]
        data = ROOT / record["companion_data"]
        assert image.exists() and image.stat().st_size > 0
        assert data.exists() and len(pd.read_csv(data)) > 0
