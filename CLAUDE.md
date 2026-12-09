# CLAUDE.md

Guidance for the **Energy Asset Digital Twin / Monitoring Platform**.

## PROJECT

A non-commercial NYSC / NMDPRA learning proof-of-concept that turns the Equinor **Volve** open
dataset into a working digital twin of an offshore asset. Three modules sit on one dataset:
(1) **production forecasting**: per-well oil-rate forecasts from daily production history,
using Arps decline-curve analysis as the physical baseline and ARIMA, Prophet, XGBoost and an
LSTM as statistical/ML challengers; (2) **drilling anomaly detection**: unsupervised scoring
of the F-9 A drilling logs with Isolation Forest, an LSTM-autoencoder and SPC control charts,
surfacing deviations (pack-off, washout, stuck-pipe signatures) for engineer review; and
(3) **digital-twin dashboard**: a Streamlit app that replays the historical record as a
simulated real-time stream, maintaining live well/asset state, KPIs and a composite health
index. Every output is decision support for a human, never an automated verdict.

## MODULES + DIRECTORIES

| Path | Responsibility |
| --- | --- |
| `src/ingestion/` | Load production `.xlsx` + drilling `.csv` into DuckDB / Parquet |
| `src/features/` | Feature engineering; leakage-safe chronological splits |
| `src/forecasting/` | Arps DCA, ARIMA, Prophet, XGBoost, LSTM; one model per well |
| `src/anomaly/` | Isolation Forest, LSTM-autoencoder, SPC control charts |
| `src/twin/` | Asset/well state objects, KPI calculations, health index |
| `src/streaming/` | Historical replay simulator (timestamp-ordered playback) |
| `app/` | Streamlit dashboard (`app/main.py`) |
| `models/` | Serialised fitted models, gitignored |
| `tests/` | pytest suite |
| `notebooks/` | Exploration only; import from `src/`, define nothing reusable |
| `data/` | `raw/`, `interim/`, `processed/`, gitignored in full |

## DATASET FACTS

- `data/raw/Volve production data.xlsx` has two sheets: `Daily Production Data`, `Monthly Production Data`.
  Key columns: `DATEPRD`, `NPD_WELL_BORE_NAME`, `ON_STREAM_HRS`, `AVG_DOWNHOLE_PRESSURE`,
  `AVG_DOWNHOLE_TEMPERATURE`, `AVG_DP_TUBING`, `AVG_ANNULUS_PRESS`, `AVG_CHOKE_SIZE_P`,
  `AVG_WHP_P`, `AVG_WHT_P`, `DP_CHOKE_SIZE`, `BORE_OIL_VOL`, `BORE_GAS_VOL`, `BORE_WAT_VOL`.
  Producing wellbores: 15/9-F-1 C, F-4, F-5, F-11, F-12, F-14, F-15 D.
- `data/raw/Norway-NA-15_47_9-F-9 A time.csv` (~427 MB) and `... depth.csv` (~5.6 MB): F-9 A
  drilling logs, time- and depth-indexed. Read the time log with chunking; never load whole.

## COMMANDS

```bash
pytest                      # run the test suite
ruff check .                # lint
streamlit run app/main.py   # launch the dashboard
```

Target interpreter is **Python 3.14** (`py -3.14 -m venv .venv`). Deep learning is **Keras 3
on the PyTorch backend**; TensorFlow has no 3.14 wheel. Set `KERAS_BACKEND=torch` before the
first `import keras`; never `import tensorflow`.

## HARD RULES (never violate)

1. **Never commit anything in `data/`, or any file > 50 MB.** Check before staging.
2. **Time series only.** Always use chronological train/test splits. Never a random split,
   never `shuffle=True`, never `train_test_split` without ordering by time.
3. **No leakage.** Never use `BORE_GAS_VOL` or `BORE_WAT_VOL` as input features to predict
   `BORE_OIL_VOL`; they are co-produced and known only after the fact.
4. **Separate models per well / borehole.** No pooled model across wellbores.
5. **Fit scalers and encoders on the training split only**, then apply to test. Never fit on
   the full series.
6. **Attribute Equinor and the Volve licence partners in the README.** The dataset is
   non-commercial (CC BY-NC-SA style).
7. **One task / one function at a time.** After changes, run the relevant tests and SHOW the
   actual output. Never claim success without pasting the run.
8. **Do not auto-commit.** Pause at logical checkpoints so the user can review and commit.
