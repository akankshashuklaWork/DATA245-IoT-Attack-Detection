"""Streamlit demo for the DATA245 IoT attack classifier (Stage 5 Random Forest).

Run locally from the repository root:
    streamlit run deployment/streamlit_app.py

The app loads only the saved, already-trained model pipelines. It never retrains
and never reads the full training dataset.
"""
from __future__ import annotations

from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "stage5_random_forest"
RESULTS_DIR = ROOT / "results" / "stage5_random_forest"
FIGURES_DIR = ROOT / "figures" / "stage5_random_forest"
# 30 held-out test records (3 per class) for the single-prediction dropdown.
SAMPLE_CSV = Path(__file__).resolve().parent / "sample_test_records.csv"
# 104 held-out test records with MITM oversampled (20 rows) for the batch demo.
BATCH_SAMPLE_CSV = Path(__file__).resolve().parent / "sample_flows.csv"
LOW_CONFIDENCE = 0.60
TABLE_PREVIEW_ROWS = 1_000

NUMERIC_FEATURES = ["duration", "src_bytes", "dst_bytes", "src_ip_bytes", "dst_ip_bytes"]
# Categories the saved encoders were fitted on (results/stage5_random_forest/
# random_forest_frozen_settings.json). Anything else would be silently encoded
# as all zeros by OneHotEncoder(handle_unknown="ignore"), so we reject it.
PROTO_VALUES = ["tcp", "udp", "icmp"]
CONN_STATE_VALUES = [
    "SF", "S0", "REJ", "OTH", "RSTO", "RSTOS0", "RSTR",
    "RSTRH", "S1", "S2", "S3", "SH", "SHR",
]
MAX_BATCH_ROWS = 50_000

MODELS = {
    "F5_PROTO": {
        "file": "Random_Forest_F5_PROTO.joblib",
        "columns": NUMERIC_FEATURES + ["proto"],
        "title": "Random Forest F5_PROTO (recommended)",
        "note": "Selected on the validation split. 5 numeric features + protocol.",
    },
    "F7": {
        "file": "Random_Forest_F7.joblib",
        "columns": NUMERIC_FEATURES + ["proto", "conn_state"],
        "title": "Random Forest F7 (exploratory)",
        "note": "Best fixed-test result. Adds connection state (conn_state).",
    },
}

CLASS_INFO = {
    "normal": "Benign traffic",
    "backdoor": "Backdoor access attempt",
    "ddos": "Distributed denial of service",
    "dos": "Denial of service",
    "injection": "Injection attack",
    "mitm": "Man-in-the-middle",
    "password": "Password / brute-force attack",
    "ransomware": "Ransomware activity",
    "scanning": "Network scanning",
    "xss": "Cross-site scripting",
}

FIELD_HELP = {
    "duration": "Connection duration in seconds",
    "src_bytes": "Payload bytes sent by the source",
    "dst_bytes": "Payload bytes sent by the destination",
    "src_ip_bytes": "IP-level bytes sent by the source",
    "dst_ip_bytes": "IP-level bytes sent by the destination",
    "proto": "Transport protocol",
    "conn_state": "Zeek connection state (used by F7 only)",
}


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading the Random Forest model...")
def load_model(name: str):
    """Load a saved pipeline once per server process and share it across users."""
    return joblib.load(MODEL_DIR / MODELS[name]["file"])


@st.cache_data
def load_samples() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_CSV)


@st.cache_data
def load_metrics() -> pd.DataFrame | None:
    path = RESULTS_DIR / "random_forest_metrics.csv"
    return pd.read_csv(path) if path.exists() else None


# --------------------------------------------------------------------------- #
# Prediction helpers
# --------------------------------------------------------------------------- #
def predict_proba(name: str, frame: pd.DataFrame) -> pd.DataFrame:
    """Return one row of class probabilities per input row."""
    model = load_model(name)
    X = frame[MODELS[name]["columns"]]
    return pd.DataFrame(model.predict_proba(X), columns=model.classes_, index=frame.index)


def probability_chart(probs: pd.Series) -> alt.Chart:
    data = probs.rename("probability").rename_axis("class").reset_index()
    top = data["probability"].idxmax()
    data["highlight"] = ["predicted" if i == top else "other" for i in data.index]
    return (
        alt.Chart(data)
        .mark_bar()
        .encode(
            x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title="Probability"),
            y=alt.Y("class:N", sort="-x", title=None),
            color=alt.Color(
                "highlight:N",
                scale=alt.Scale(domain=["predicted", "other"], range=["#d62728", "#9aa5b1"]),
                legend=None,
            ),
            tooltip=["class", alt.Tooltip("probability:Q", format=".1%")],
        )
        .properties(height=280)
    )


def show_single_result(name: str, probs: pd.Series, actual: str | None) -> None:
    predicted = probs.idxmax()
    st.markdown(f"**{MODELS[name]['title']}**")
    st.metric("Predicted class", predicted)
    st.caption(f"{CLASS_INFO.get(predicted, '')} · model probability {probs.max():.1%}")
    if actual:
        if predicted == actual:
            st.success(f"Correct: the true label is **{actual}**.")
        else:
            st.error(f"Incorrect: the true label is **{actual}**.")
    st.altair_chart(probability_chart(probs), width="stretch")


def show_batch_summary(output: pd.DataFrame, active: list[str]) -> None:
    """Normal-vs-attack counts and detection errors (when labels exist)."""
    st.subheader("Summary")
    name = active[0]
    if len(active) > 1:
        name = st.radio("Summarize predictions from", active, horizontal=True, key="summary_model")
    predicted = output[f"predicted_{name}"].dropna()
    total = len(predicted)
    is_attack = predicted != "normal"
    n_attack = int(is_attack.sum())
    n_normal = total - n_attack

    n_low = int(output.loc[predicted.index, f"low_confidence_{name}"].sum())

    row = st.columns(4)
    row[0].metric("Records predicted", f"{total:,}")
    row[1].metric("Predicted normal", f"{n_normal:,}  ({n_normal / total:.0%})")
    row[2].metric("Predicted attacks", f"{n_attack:,}  ({n_attack / total:.0%})")
    row[3].metric(
        "Low-confidence rows", f"{n_low:,}",
        help=f"Rows where the top class has under {LOW_CONFIDENCE:.0%} probability. Treat these cautiously.",
    )

    has_actual = "actual_type" in output.columns
    if has_actual:
        actual = output.loc[predicted.index, "actual_type"].astype(str).str.strip().str.lower()
        actual_attack = actual != "normal"
        missed = int((actual_attack & ~is_attack).sum())
        false_alarms = int((~actual_attack & is_attack).sum())
        row = st.columns(3)
        row[0].metric("Exact-class accuracy", f"{(predicted == actual).mean():.1%}")
        row[1].metric(
            "Attacks missed", f"{missed:,} of {int(actual_attack.sum()):,}",
            help="Records that were really attacks but were predicted as normal.",
        )
        row[2].metric(
            "False alarms", f"{false_alarms:,} of {int((~actual_attack).sum()):,}",
            help="Records that were really normal but were flagged as an attack.",
        )

    st.subheader("Predicted classes")
    # Every class appears (with 0 if never predicted) so charts are comparable across files.
    class_counts = predicted.value_counts().reindex(sorted(CLASS_INFO), fill_value=0)
    st.bar_chart(
        class_counts.rename_axis("class").rename("records"),
        x_label="", y_label="", color="#2b67c1", width="stretch",
    )

    if has_actual:
        st.subheader("Recall by actual class")
        st.caption("Share of each class's records the model labeled correctly. "
                   "Overall accuracy can look high while a rare class such as MITM is missed.")
        recall = (
            pd.DataFrame({"actual": actual, "correct": predicted == actual})
            .groupby("actual")["correct"].agg(records="size", recall="mean")
            .reset_index().rename(columns={"actual": "class"})
        )
        st.dataframe(
            recall,
            hide_index=True,
            width="stretch",
            column_config={
                "class": st.column_config.TextColumn("Class"),
                "records": st.column_config.NumberColumn("Records"),
                "recall": st.column_config.ProgressColumn("Recall", format="percent", min_value=0, max_value=1),
            },
        )
        with st.expander("Confusion matrix (rows = actual, columns = predicted)"):
            st.dataframe(pd.crosstab(actual.rename("actual"), predicted.rename("predicted")), width="stretch")


def validate_batch(frame: pd.DataFrame, columns: list[str]) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Coerce types and flag invalid rows. Returns (clean frame, valid mask, messages)."""
    messages: list[str] = []
    clean = frame.copy()
    valid = pd.Series(True, index=clean.index)
    for col in NUMERIC_FEATURES:
        clean[col] = pd.to_numeric(clean[col], errors="coerce")
        bad = clean[col].isna() | (clean[col] < 0)
        if bad.any():
            messages.append(f"`{col}`: {int(bad.sum())} row(s) are missing, non-numeric, or negative.")
        valid &= ~bad
    allowed = {"proto": PROTO_VALUES, "conn_state": CONN_STATE_VALUES}
    for col in [c for c in columns if c in allowed]:
        # Match case-insensitively, then use the model's own spelling ("TCP" -> "tcp", "sf" -> "SF").
        canonical = {value.lower(): value for value in allowed[col]}
        typed = clean[col].astype(str).str.strip()
        clean[col] = typed.str.lower().map(canonical).fillna(typed)
        bad = ~clean[col].isin(allowed[col])
        if bad.any():
            unseen = sorted(clean.loc[bad, col].unique())[:5]
            messages.append(f"`{col}`: {int(bad.sum())} row(s) have values the model never saw, e.g. {unseen}.")
        valid &= ~bad
    return clean, valid, messages


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="IoT Attack Classifier", page_icon="🛡️", layout="wide")

with st.sidebar:
    st.header("Model")
    compare = st.toggle(
        "Compare with F7",
        value=False,
        help="Also run the seven-feature model, which needs conn_state. "
        "Loads a second model (about 200 MB more memory).",
    )
    active = ["F5_PROTO"] + (["F7"] if compare else [])
    for name in active:
        st.markdown(f"**{MODELS[name]['title']}**")
        st.caption(MODELS[name]["note"])
    st.caption("300 trees, scikit-learn 1.8.0, trained on 140,812 deduplicated ToN-IoT network records.")
    st.divider()
    st.warning(
        "**Research prototype.** This classifies network-flow features that were "
        "already calculated. It does not capture or monitor live traffic and is "
        "not a production intrusion detection system."
    )

st.title("🛡️ IoT Network Attack Classifier")
st.write(
    "DATA245 project demo. Enter a network-flow record and the Random Forest predicts "
    "which of 10 traffic classes it belongs to (normal or one of nine attack types)."
)

samples = load_samples()
needed_columns = MODELS["F7" if compare else "F5_PROTO"]["columns"]

tab_single, tab_batch, tab_results = st.tabs(["Single prediction", "Batch CSV", "Model results"])

# ---------------------------- Single prediction ---------------------------- #
with tab_single:
    defaults = {"duration": 0.0, "src_bytes": 0.0, "dst_bytes": 0.0, "src_ip_bytes": 0.0,
                "dst_ip_bytes": 0.0, "proto": "tcp", "conn_state": "SF"}
    for key, value in defaults.items():
        st.session_state.setdefault(f"in_{key}", value)
    st.session_state.setdefault("actual_label", None)

    sample_labels = ["Custom input"] + [
        f"Test record #{r.test_row_index} (true label: {r.actual_type})" for r in samples.itertuples()
    ]

    def fill_from_sample() -> None:
        choice = st.session_state["sample_choice"]
        if choice == "Custom input":
            st.session_state["actual_label"] = None
            return
        row = samples.iloc[sample_labels.index(choice) - 1]
        for col in NUMERIC_FEATURES:
            st.session_state[f"in_{col}"] = float(row[col])
        st.session_state["in_proto"] = row["proto"]
        st.session_state["in_conn_state"] = row["conn_state"]
        st.session_state["actual_label"] = row["actual_type"]

    st.selectbox(
        "Start from a real held-out test record, or enter your own values",
        sample_labels,
        key="sample_choice",
        on_change=fill_from_sample,
        help="These 30 records come from the test split, which the model never saw during training.",
    )

    def clear_actual() -> None:
        # Editing a field means the record no longer matches its true label.
        st.session_state["actual_label"] = None

    with st.container(border=True):
        cols = st.columns(3)
        for i, col in enumerate(NUMERIC_FEATURES):
            cols[i % 3].number_input(
                col, min_value=0.0, step=1.0, format="%.6f" if col == "duration" else "%.0f",
                key=f"in_{col}", help=FIELD_HELP[col], on_change=clear_actual,
            )
        cols[2].selectbox("proto", PROTO_VALUES, key="in_proto", help=FIELD_HELP["proto"], on_change=clear_actual)
        if compare:
            cols[0].selectbox("conn_state", CONN_STATE_VALUES, key="in_conn_state",
                              help=FIELD_HELP["conn_state"], on_change=clear_actual)
        submitted = st.button("Predict", type="primary")

    if submitted:
        record = pd.DataFrame([{c: st.session_state[f"in_{c}"] for c in defaults}])
        result_cols = st.columns(len(active))
        for col_area, name in zip(result_cols, active):
            with col_area:
                probs = predict_proba(name, record).iloc[0]
                show_single_result(name, probs, st.session_state["actual_label"])

# -------------------------------- Batch CSV -------------------------------- #
with tab_batch:
    st.write(
        f"Upload a CSV with these columns: `{', '.join(needed_columns)}`. Extra columns are kept "
        "but ignored. An optional `type` (or `actual_type`) column with the true class lets the "
        "app score its own accuracy and per-class recall."
    )
    st.download_button(
        "Download sample CSV (104 held-out test records)",
        BATCH_SAMPLE_CSV.read_bytes(),
        file_name="sample_flows.csv",
        mime="text/csv",
    )
    uploaded = st.file_uploader("Upload CSV", type="csv")
    # Remember the choice in session state so results survive later reruns
    # (changing the summary model, clicking download, etc.).
    if st.button("Or run the sample CSV"):
        st.session_state["use_sample"] = True
    if uploaded is not None:
        st.session_state["use_sample"] = False

    batch = None
    if uploaded is not None:
        try:
            batch = pd.read_csv(uploaded)
        except Exception as exc:  # noqa: BLE001 - show any parse error to the user
            st.error(f"Could not read that CSV: {exc}")
    elif st.session_state.get("use_sample"):
        batch = pd.read_csv(BATCH_SAMPLE_CSV)

    if batch is not None:
        # Accept "Duration", " proto " etc., and the dataset's own `type` label column.
        batch.columns = [str(c).strip().lower() for c in batch.columns]
        if "actual_type" not in batch.columns and "type" in batch.columns:
            batch = batch.rename(columns={"type": "actual_type"})
        missing = [c for c in needed_columns if c not in batch.columns]
        if batch.empty:
            st.error("The file has no rows.")
        elif missing:
            st.error(f"Missing required column(s): {', '.join(missing)}")
        elif len(batch) > MAX_BATCH_ROWS:
            st.error(f"Please upload at most {MAX_BATCH_ROWS:,} rows (got {len(batch):,}).")
        else:
            clean, valid, messages = validate_batch(batch, needed_columns)
            for msg in messages:
                st.warning(msg)
            if not valid.any():
                st.error("No valid rows to predict.")
            else:
                output = batch.copy()
                for name in active:
                    probs = predict_proba(name, clean[valid])
                    output.loc[valid, f"predicted_{name}"] = probs.idxmax(axis=1)
                    output.loc[valid, f"confidence_{name}"] = probs.max(axis=1).round(4)
                    output.loc[valid, f"low_confidence_{name}"] = probs.max(axis=1) < LOW_CONFIDENCE
                st.success(f"Predicted {int(valid.sum()):,} of {len(batch):,} rows.")

                show_batch_summary(output, active)

                st.subheader("Predictions")
                st.dataframe(output.head(TABLE_PREVIEW_ROWS), width="stretch", hide_index=True)
                if len(output) > TABLE_PREVIEW_ROWS:
                    st.caption(f"Showing the first {TABLE_PREVIEW_ROWS:,} rows. The download contains all rows.")
                st.download_button(
                    "Download predictions",
                    output.to_csv(index=False).encode(),
                    file_name="predictions.csv",
                    mime="text/csv",
                    type="primary",
                )

# ------------------------------ Model results ------------------------------ #
with tab_results:
    metrics = load_metrics()
    if metrics is not None:
        st.subheader("Recommended model")
        st.success(
            "**Random Forest F5_PROTO** was selected using the validation split. It gives the "
            "strongest overall validation performance while keeping the normal-traffic "
            "false-alarm rate low. F7 is retained as an exploratory comparison."
        )

        recommended = metrics[metrics["feature_set"] == "F5_PROTO"].set_index("split")
        if {"validation", "test"} <= set(recommended.index):
            validation_row = recommended.loc["validation"]
            test_row = recommended.loc["test"]
            cards = st.columns(4)
            summary_metrics = [
                ("Accuracy", "accuracy", "Share of all records classified correctly."),
                ("Macro-F1", "macro_f1", "Average F1 score across all 10 classes, giving every class equal weight."),
                ("MITM recall", "mitm_recall", "Share of real man-in-the-middle records detected correctly."),
                ("False-alarm rate", "normal_to_attack_fpr", "Share of normal records incorrectly flagged as attacks. Lower is better."),
            ]
            for card, (label, column, help_text) in zip(cards, summary_metrics):
                card.metric(
                    label,
                    f"{validation_row[column]:.1%}",
                    f"Test: {test_row[column]:.1%}",
                    delta_color="off",
                    help=f"Validation value shown first. {help_text}",
                )

        view = metrics[["feature_set", "split", "accuracy", "macro_f1", "mitm_recall", "normal_to_attack_fpr",
                        "input_feature_count", "ms_per_1000_single_run"]].rename(columns={
            "feature_set": "Configuration", "split": "Split", "accuracy": "Accuracy",
            "macro_f1": "Macro-F1", "mitm_recall": "MITM recall",
            "normal_to_attack_fpr": "False-alarm rate (normal)",
            "input_feature_count": "Input fields", "ms_per_1000_single_run": "ms per 1,000 rows",
        })

        st.caption(
            "The large value on each card is the validation result used for model selection; "
            "the smaller value is the final held-out test result."
        )

        overview_tab, recall_tab, alarm_tab, importance_tab, stability_tab = st.tabs([
            "Overview",
            "Class recall",
            "False alarms",
            "Feature importance",
            "Stability",
        ])

        with overview_tab:
            st.markdown("#### Complete Random Forest comparison")
            st.write(
                "All four configurations use the same Random Forest algorithm. They differ "
                "only in which input fields are provided to the model."
            )
            st.dataframe(
                view.style.format({c: "{:.3f}" for c in ["Accuracy", "Macro-F1", "MITM recall",
                                                         "False-alarm rate (normal)"]}
                                  | {"ms per 1,000 rows": "{:.1f}"}),
                width="stretch", hide_index=True,
            )
            st.caption(
                "Source: results/stage5_random_forest/random_forest_metrics.csv "
                "(validation and test, 24,831 rows each)."
            )

        result_sections = [
            (
                recall_tab,
                "Recall on difficult classes",
                "01_three_model_difficult_recall.png",
                "Higher bars are better. This chart focuses on MITM, ransomware, and XSS "
                "because they were the most difficult or split-sensitive classes; all 10 "
                "classes are still included in the overall metrics.",
            ),
            (
                alarm_tab,
                "Macro-F1 versus false alarms",
                "02_three_model_macro_false_alarm.png",
                "The strongest models appear toward the upper-left: higher Macro-F1 and fewer "
                "normal records incorrectly flagged as attacks.",
            ),
            (
                importance_tab,
                "Random Forest feature importance",
                "04_random_forest_grouped_importance.png",
                "Longer bars mean the saved Random Forest used that input more often when "
                "making splits. Importance is descriptive, not proof that a feature causes an attack.",
            ),
            (
                stability_tab,
                "Stability across 10 repeated splits",
                "05_random_forest_split_stability.png",
                "Values near zero mean a configuration behaved similarly to F5. Large positive "
                "or negative changes show that recall depended strongly on the particular data split.",
            ),
        ]
        for section, title, file_name, explanation in result_sections:
            with section:
                st.markdown(f"#### {title}")
                st.write(explanation)
                path = FIGURES_DIR / file_name
                if path.exists():
                    st.image(str(path), width="stretch")
                else:
                    st.info("This saved figure is not available in the deployment package.")
    else:
        st.info("The saved Stage 5 metrics are not available in the deployment package.")
