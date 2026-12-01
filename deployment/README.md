# Streamlit deployment

Demo app for the Stage 5 Random Forest. It loads the saved, already-trained
pipelines and never retrains or reads the full dataset.

**Research prototype:** it classifies network-flow features that were already
calculated. It does not capture or monitor live traffic.

## What the app does

- **Single prediction:** pick one of 30 real held-out test records (or type your
  own values) and get the predicted class, a probability chart for all 10
  classes, and whether the prediction matches the true label.
- **Batch CSV:** upload a CSV (or run the 104-record sample) and get:
  - counts of predicted normal vs attack, and low-confidence rows (top class under 60%)
  - accuracy, attacks missed, and false alarms when the file has true labels
  - a chart of predicted classes, per-class recall, and a confusion matrix
  - a downloadable predictions file
- **Model results:** saved Stage 5 metrics and charts.
- **Compare with F7** (sidebar): also runs the seven-feature model side by side.
  F5_PROTO is always the default.

## CSV format for batch predictions

| Column | Required | Notes |
|---|---|---|
| `duration`, `src_bytes`, `dst_bytes`, `src_ip_bytes`, `dst_ip_bytes` | Yes | Non-negative numbers |
| `proto` | Yes | `tcp`, `udp` or `icmp` |
| `conn_state` | Only with "Compare with F7" | One of the 13 Zeek states the model saw, e.g. `SF`, `S0`, `REJ` |
| `type` or `actual_type` | No | True class; turns on accuracy, recall and the confusion matrix |

Column names and category values are case-insensitive. Extra columns are kept
but ignored. Rows with missing, negative or unknown values are skipped with a
warning instead of being guessed. Limit: 50,000 rows per file.

## Run locally (from the repo root, Python 3.12)

    pip install -r deployment/requirements.txt
    streamlit run deployment/streamlit_app.py

## Deploy to Streamlit Community Cloud

1. Push to GitHub.
2. On https://share.streamlit.io choose repo
   `akankshashuklaWork/DATA245-IoT-Attack-Detection`, branch `main`,
   main file `deployment/streamlit_app.py`.
3. Under **Advanced settings**, choose **Python 3.12**.
4. Click **Deploy**.

Streamlit Cloud uses the `requirements.txt` next to the app file first, so
`deployment/requirements.txt` is picked up automatically instead of the
heavier root `requirements.txt`.

## Files

In this folder:

| File | Purpose |
|---|---|
| `streamlit_app.py` | The app |
| `requirements.txt` | Pinned package versions |
| `sample_test_records.csv` | Single-prediction example dropdown (30 held-out test records, 3 per class) |
| `sample_flows.csv` | Batch CSV sample (104 held-out test records, MITM oversampled to 20) |

Elsewhere in the repo (must be committed, not git-ignored):

| Path | Used for |
|---|---|
| `models/stage5_random_forest/Random_Forest_F5_PROTO.joblib` | Default model |
| `models/stage5_random_forest/Random_Forest_F7.joblib` | "Compare with F7" mode |
| `results/stage5_random_forest/random_forest_metrics.csv` | Model results tab |
| `figures/stage5_random_forest/*.png` | Model results tab |

## Version pins

- **scikit-learn 1.8.0, numpy 1.26.4, pandas 2.1.4, joblib 1.6.0** match the
  environment the models were trained in. Other versions may fail to load the
  models or give different results.
- **pyarrow 19.0.1**: newer pyarrow (installed by Streamlit) requires NumPy 2
  and crashes on import with numpy 1.26.4.

## Memory

Measured locally: the app uses about 550 MB with the default F5_PROTO model.
"Compare with F7" loads a second model, adding about 200 MB (about 750 MB in
total). F7 is loaded only when the comparison is switched on. If the app runs
out of memory on the free tier, keep comparison off or deploy on Hugging Face
Spaces instead.
