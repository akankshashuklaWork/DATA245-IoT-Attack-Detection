"""Deployment-package checks that do not require a running Streamlit server."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
DEPLOYMENT = ROOT / "deployment"
MODEL_DIR = ROOT / "models" / "stage5_random_forest"

NUMERIC_FEATURES = [
    "duration",
    "src_bytes",
    "dst_bytes",
    "src_ip_bytes",
    "dst_ip_bytes",
]
MODEL_CONFIGS = {
    "F5_PROTO": {
        "path": MODEL_DIR / "Random_Forest_F5_PROTO.joblib",
        "columns": [*NUMERIC_FEATURES, "proto"],
    },
    "F7": {
        "path": MODEL_DIR / "Random_Forest_F7.joblib",
        "columns": [*NUMERIC_FEATURES, "proto", "conn_state"],
    },
}
EXPECTED_CLASSES = {
    "backdoor",
    "ddos",
    "dos",
    "injection",
    "mitm",
    "normal",
    "password",
    "ransomware",
    "scanning",
    "xss",
}


def test_deployment_package_is_self_contained() -> None:
    required = {
        "streamlit_app.py",
        "requirements.txt",
        "README.md",
        "sample_test_records.csv",
        "sample_flows.csv",
    }
    assert required <= {path.name for path in DEPLOYMENT.iterdir()}

    source = (DEPLOYMENT / "streamlit_app.py").read_text(encoding="utf-8")
    compile(source, str(DEPLOYMENT / "streamlit_app.py"), "exec")

    documentation = (DEPLOYMENT / "README.md").read_text(encoding="utf-8")
    assert "streamlit run deployment/streamlit_app.py" in documentation
    assert "deployment/requirements.txt" in documentation


def test_streamlit_dependency_versions_match_saved_model_environment() -> None:
    requirements = {
        line.strip()
        for line in (DEPLOYMENT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    assert {
        "scikit-learn==1.8.0",
        "numpy==1.26.4",
        "pandas==2.1.4",
        "joblib==1.6.0",
    } <= requirements
    assert any(line.startswith("streamlit==") for line in requirements)


def test_single_record_samples_are_held_out_and_labelled_correctly() -> None:
    samples = pd.read_csv(DEPLOYMENT / "sample_test_records.csv")
    assert len(samples) == 30
    assert samples["actual_type"].value_counts().eq(3).all()

    raw = pd.read_csv(ROOT / "data" / "train_test_network.csv", low_memory=False)
    clean = raw.drop_duplicates().reset_index(drop=True)
    split = pd.read_csv(ROOT / "results" / "fixed_split_assignments.csv").set_index(
        "deduplicated_row_index"
    )

    row_indices = samples["test_row_index"].astype(int)
    assert split.loc[row_indices, "split"].eq("test").all()

    source_rows = clean.loc[row_indices].reset_index(drop=True)
    sample_rows = samples.reset_index(drop=True)
    for column in [*NUMERIC_FEATURES, "proto", "conn_state"]:
        if column in NUMERIC_FEATURES:
            np.testing.assert_allclose(
                pd.to_numeric(sample_rows[column]),
                pd.to_numeric(source_rows[column]),
            )
        else:
            assert sample_rows[column].astype(str).equals(source_rows[column].astype(str))
    assert sample_rows["actual_type"].astype(str).equals(source_rows["type"].astype(str))


@pytest.mark.parametrize("configuration", MODEL_CONFIGS)
def test_saved_deployment_models_predict_samples(configuration: str) -> None:
    config = MODEL_CONFIGS[configuration]
    model = joblib.load(config["path"])
    assert list(model.feature_names_in_) == config["columns"]
    assert set(model.classes_) == EXPECTED_CLASSES

    samples = pd.read_csv(DEPLOYMENT / "sample_test_records.csv")
    probabilities = model.predict_proba(samples[config["columns"]])
    predictions = model.predict(samples[config["columns"]])

    assert probabilities.shape == (len(samples), len(EXPECTED_CLASSES))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert set(predictions) <= EXPECTED_CLASSES
