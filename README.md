# Network Intrusion Detection - FastAPI + Streamlit

**Soufiane Moussaoui - Ferdaousse Farnani, encadrant: M. Moumen Idriss, 5CIRA-G1**

Upload a CSV of network flows, click **Analyze**, get an AI verdict per flow (Normal / Attack), the attack
category, a confidence score, a SHAP explanation, charts, and a downloadable result file.
Pure Python, runs locally, no cloud, no database. Academic, defensive project: it only reads dataset files,
it never touches a network.

```
User -> Streamlit dashboard -> FastAPI -> validation + preprocessing -> Random Forest -> prediction + SHAP -> dashboard
```

> **How to read the results.** The 93 automated tests run on small **synthetic** data (generated on the fly, only
> to check the code works). Every number shown in the dashboard or in `reports/` comes from running the scripts on the
> **official UNSW-NB15 files** (section 3); this README does not copy any result, so nothing can go stale.
> Timing on the authors' computer: about 2 minutes for the three supervised models, about 11 seconds for the Isolation
> Forest and about 2.5 minutes for the MLP. If the dashboard shows a "SYNTHETIC" warning, the results are not real.

**Models compared (all evaluated the same way on the official test set):** Logistic Regression (baseline), Random Forest
(deployed, with SHAP), Histogram Gradient Boosting, Isolation Forest (anomaly detector) and a PyTorch MLP (deep learning).

---

## 1. Dataset: UNSW-NB15

| | |
|---|---|
| Official page | https://research.unsw.edu.au/projects/unsw-nb15-dataset |
| Official download (the "HERE" link on that page) | https://unsw-my.sharepoint.com/:f:/g/personal/z5025758_ad_unsw_edu_au/EnuQZZn3XuNBjgfcUu4DIVMBLCHyoLHqOswirpOQifr1ag?e=gKWkLS |
| Files you need | `UNSW_NB15_training-set.csv` (~175k flows) and `UNSW_NB15_testing-set.csv` (~82k flows), and optionally `UNSW-NB15_features.csv` (column descriptions) |
| Not needed | the huge raw PCAPs and the four 2.5M-row CSVs |
| License | free for academic use; commercial use needs the authors' permission. **Cite the authors** (the papers are listed on the official page) |
| Account needed | none (opens in a browser; the folder layout on the share may change, look for the exact file names) |

**Why this dataset.** It is public, labelled, tabular (flow statistics, no payload), comes with an *official*
train/test split, and has 9 attack families plus normal traffic, so it supports both "attack or not" and
"which attack" with a laptop CPU.

**Features (42).** Flow statistics computed from traffic: duration (`dur`), protocol / service / TCP state
(`proto`, `service`, `state`), packet and byte counts (`spkts`, `dpkts`, `sbytes`, `dbytes`), rates and loads,
TTLs, packet loss, jitter, inter-packet times, TCP window/RTT values, HTTP/FTP indicators, and "connection
counters" (`ct_*`: how many similar connections occurred recently). `id`, `attack_cat` and `label` are *not*
features. See `UNSW-NB15_features.csv` for the official descriptions.

**Labels (`attack_cat`).** `Normal`, `Generic`, `Exploits`, `Fuzzers`, `DoS`, `Reconnaissance`, `Analysis`,
`Backdoor`, `Shellcode`, `Worms`. `label` is the binary version (0 = normal, 1 = attack).

**Known weaknesses (say them in your report).** Lab-generated 2015 traffic with synthetic attacks; published
analyses report class overlap and labelling artefacts; some classes are tiny (Worms ~130 training rows).
Scores here do not predict real-world performance.

**Fallback mirrors** (unofficial; verify row counts and column names, cite the original authors):
Hugging Face `wwydmanski/UNSW-NB15` (parquet), Kaggle `dhoogla/unswnb15`, Hugging Face `Mireu-Lab/UNSW-NB15`.
`training/train.py` also accepts `.parquet` files, but they must contain the `attack_cat` column.

---

## 2. Install

Requirements: Python 3.13 and git. Tested with Python 3.13.18. A Python version newer than 3.13 can be too new
for some libraries (`shap`/`numba` are the usual problem); if `pip install` fails, install Python 3.13 or use
[`uv`](https://docs.astral.sh/uv/) (see below).
Prefer containers? Skip this section and use Docker (see "Alternative: Docker" below).
`requirements.txt` includes PyTorch (`torch`, large download; the CPU is enough, no GPU needed).

```bash
cd network-ids
python -m venv .venv
# activate the environment:
#   Linux / macOS:        source .venv/bin/activate
#   Windows (PowerShell): .venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
python -m pytest -q          # expect: 94 passed
```

With `uv` instead of `pip`: `uv venv --python 3.13 .venv`, activate it as above, then
`uv pip install -r requirements.txt`.

---

## 3. Get the data, train, run

```bash
# activate the virtual environment first (see section 2)

# 1. place the two CSV files in data/raw/ then verify them
python -m training.check_dataset
#    expect 175341 and 82332 rows for the official files; it also reports duplicates and train/test overlap

# 2. train + evaluate the supervised models: Logistic Regression, Random Forest (deployed), HGB
#    (writes models/ids_model.joblib, models/metrics.json and reports/)
python -m training.train
#    add --quick for a fast, smaller run; --class-weight balanced to trade false alarms for rare-class recall

# 3. the other two models of the comparison (each writes its own models/ and reports/ files,
#    it never overwrites the app's model or metrics.json)
python -m training.isolation_forest        # anomaly detector, fitted on Normal flows only
python -m training.mlp                     # PyTorch MLP (--max-epochs 100 to give it more time, --seed N)

# 4. probability calibration and data exploration (both feed dashboard sections)
python -m training.calibration --models random_forest,mlp_pytorch
python -m training.explore                 # statistics of the TRAINING file only

# 5. start the backend (terminal 1)
uvicorn backend.main:app --host 127.0.0.1 --port 8000     # docs: http://127.0.0.1:8000/docs

# 6. start the dashboard (terminal 2, same folder, venv activated)
streamlit run frontend/app.py                              # http://localhost:8501
```

Steps 3 and 4 are optional for the app to run: the dashboard sections that need their files say which command
creates them. Run them in this order, because the comparison table and calibration read the files written before.

### Alternative: Docker (one image, API + dashboard)

The single `Dockerfile` builds an image with both services. Your data, trained model and reports stay on your
disk through mounted folders. Install Docker from https://docs.docker.com/get-docker/ for your system.
The commands below use `$PWD` (bash/zsh); in PowerShell use `${PWD}` instead.

```bash
docker build -t network-ids .

# put the two CSV files in data/raw/ first, then train (writes models/ and reports/ on your disk):
docker run --rm -v "$PWD/data:/app/data" -v "$PWD/models:/app/models" -v "$PWD/reports:/app/reports" \
    network-ids python -m training.train

# run API + dashboard (train BEFORE starting: the model is loaded at start-up)
docker run --rm -p 8501:8501 -p 8000:8000 \
    -v "$PWD/data:/app/data" -v "$PWD/models:/app/models" -v "$PWD/reports:/app/reports" network-ids
# dashboard: http://localhost:8501     API docs: http://localhost:8000/docs
```

Every other script runs the same way: keep the `-v` options (otherwise the results are lost when the container
ends) and replace the last part, e.g. `... network-ids python -m training.isolation_forest`,
`... network-ids python -m training.mlp`, `... network-ids python -m training.calibration --models random_forest,mlp_pytorch`,
`... network-ids python -m training.explore` or `... network-ids python -m pytest -q`.
The image contains a copy of the code: **rebuild it (`docker build -t network-ids .`) after every code change.**
Files written into the mounted folders belong to uid 1000; on Linux, if your user id
differs (`id -u`), add `--user "$(id -u):$(id -g)"`. If you retrain while the container is running, restart it.
Bind the ports to localhost (`-p 127.0.0.1:8501:8501`) to keep the app private to your machine.

**Try the app before you have the real data** (synthetic data, clearly flagged in the UI, meaningless results):

```bash
python -m training.make_synthetic --out data/synthetic
python -m training.train --train data/synthetic/UNSW_NB15_training-set.csv \
                         --test  data/synthetic/UNSW_NB15_testing-set.csv --quick
python -m training.demo_flows --test data/synthetic/UNSW_NB15_testing-set.csv --out data/demo/demo_SYNTHETIC.csv
```

---

## 4. Demo scenario

1. Build the demo file from the **official test set** (flows the model never trained on):
   `python -m training.demo_flows` -> `data/demo/demo_flows.csv` (300 flows, every class present).
2. Start API + dashboard. In **Explore the data** show the class imbalance, duplicates and the most informative
   features. In **Model & evaluation** show the comparison of the five models (table, detection vs false alarms,
   training and inference cost), the confusion matrix, the data audit and the calibration section.
3. In **Analysis** upload `demo_flows.csv`, click **Analyze**. Show: totals, attack distribution, confidence.
4. The file contains the true labels, so the dashboard shows precision/recall and the **missed attacks (FN)** and
   **false alarms (FP)** tables. Move the **threshold** slider: lower = fewer missed attacks, more false alarms.
5. Select a row in *Detected attacks*: read the SHAP explanation. Then type the number of a *missed* attack to show
   honestly why the model got it wrong.
6. Download the results CSV. Optionally `curl` the API (below).

What you can truthfully claim: the flows were held out from training, metrics come from `training/train.py`
(rerunnable), the same metrics are computed for every model, and errors and dataset limits are shown, not hidden.

---

## 5. API

Interactive docs: http://127.0.0.1:8000/docs

| Endpoint | Purpose |
|---|---|
| `GET /health` | status, whether a model is loaded, whether it was trained on synthetic data |
| `GET /model/info` | classes, expected columns, training metadata, evaluation metrics |
| `POST /predict` | JSON `{"flows":[{...}], "threshold":0.5, "explain_limit":25}` |
| `POST /predict/csv` | multipart CSV upload (what the dashboard uses); query `threshold`, `explain_limit` |
| `POST /explain` | one flow -> SHAP contributions for the predicted (or a chosen) class |

```bash
curl -s -X POST "http://127.0.0.1:8000/predict/csv?explain_limit=3" -F "file=@data/demo/demo_flows.csv" | python -m json.tool | head -40
```

Per flow: `prediction` (Normal/Attack), `attack_type`, `confidence`, `attack_probability`, and for flagged flows
`explanation` + `top_features`. Bad input gets a clear error: **422** for missing columns / non-numeric values /
malformed requests (details name the columns), **400** for unreadable or empty files, **413** for oversized files,
**503** when no model is trained. Missing numeric values are filled with the training median and reported as warnings.

---

## 6. How it works and why

| Part | Choice | Reason |
|---|---|---|
| Baseline | Logistic Regression (log-scaled, standardised, one-hot) | simple, interpretable reference |
| Main model | Random Forest (deployed) | strong on tabular flows, exact SHAP via `TreeExplainer` |
| Alternative | Histogram Gradient Boosting | compared on equal footing |
| Anomaly detector | Isolation Forest fitted on Normal flows only; score = percentile of normal traffic; threshold = 5% false-alarm budget chosen on validation | needs no attack labels; says "unusual", cannot name the attack, so no macro-F1 |
| Deep learning | PyTorch MLP (256-128-64, batch norm, dropout), early stopping on validation loss, refit for the same number of epochs | the mandatory DL comparison on tabular data |
| Calibration | none / sigmoid / isotonic chosen by cross-validated Brier score on validation, measured once on test | checks whether P(attack) can be trusted; it may not help (see `reports/calibration_*`) |
| Attack probability | `P(attack) = 1 - P(Normal)` from one multi-class model | one model gives type *and* alert score |
| Decision | alert when `P(attack) >= threshold` (default 0.5, adjustable) | lets analysts trade FN vs FP |

**Evaluation protocol** (`python -m training.train`): official train file -> duplicates dropped -> 80/20 fit/validation
split; models fitted on *fit*, scored on *validation* (also gives the threshold trade-off curve); then refitted on the
full de-duplicated training set and scored **once** on the official test file. Nothing is tuned on the test file.
Reported: accuracy, precision, recall, F1, FPR/FNR, FN and FP counts, PR-AUC, confusion matrices, per-class results,
macro-F1, inference latency; plus results restricted to test rows whose features never appear in training.
Output: `models/metrics.json` and `reports/*.csv`. `isolation_forest`, `mlp` and `calibration` follow the same split,
seed and rules and write `reports/isolation_forest_*`, `reports/mlp_*` and `reports/calibration_*`
(each includes a `*_comparison_row.csv` with the same columns as `model_comparison.csv`).

**Design decision worth knowing.** Class weighting (`--class-weight balanced`) is *off* by default. In a smoke test it
pushed P(Normal) down for ordinary flows so almost every normal flow was flagged (FPR ~100%). Unweighted training keeps
probabilities faithful to class frequencies; the price is lower recall on rare classes, visible in the per-class table.

---

## 7. Project structure

```
network-ids/
├── backend/            FastAPI app: main.py (endpoints), model.py (inference + SHAP),
│                       preprocessing.py (validation, shared with training), schemas.py
├── frontend/           Streamlit: app.py (UI), analysis.py (logic), charts.py, api_client.py,
│                       exploration.py ("Explore the data" tab), comparison.py (model comparison + calibration)
├── training/           train.py (supervised models), isolation_forest.py, mlp.py, calibration.py,
│                       explore.py, data.py (audit), metrics.py, check_dataset.py,
│                       demo_flows.py, make_synthetic.py
├── tests/              94 tests (preprocessing, training, API, dashboard, each model, calibration, exploration)
├── data/{raw,synthetic,demo}/   datasets (git-ignored except .gitkeep)
├── models/  reports/   generated by the training scripts (git-ignored)
├── Dockerfile          one image running API (8000) + dashboard (8501)
├── requirements.txt    exact tested versions
└── README.md
```

## 8. Limits and security notes

- Results on UNSW-NB15 say little about real networks (see "Known weaknesses"). Do not claim otherwise.
- The model sees flow statistics only; unseen attack types are not covered.
- Explanations (SHAP) show what influenced the model, not proof that a flow is malicious. Only the Random Forest
  (the deployed model) is explained; the MLP and the Isolation Forest are compared but not served by the API.
- Neural-network results vary with the random seed: repeat with several `--seed` values before claiming a difference.
- Calibration is learned on validation data and measured on the test set; because the official test traffic differs
  from the training traffic it can help only a little, or not at all. The result is reported either way.
- Inference time is measured per model (ms per 1000 flows); end-to-end time through the API was not measured.
- The deployed model is a `joblib` file: loading it can execute code. Only load models you trained yourself.
- SHAP latency on the full-size real model was not measured: batch requests explain at most `explain_limit`
  flows (default 25) and the dashboard explains single flows on demand.
- `IDS_MODEL_DIR`, `IDS_MAX_ROWS` (default 200000), `IDS_MAX_UPLOAD_MB` (default 100) and `IDS_API_URL`
  (dashboard) are optional environment variables.
## Contributors

Ferdaousse 
Soufiane
## Contributors

This project is developed collaboratively. Contributions include documentation improvements, testing, development, and security enhancements.
