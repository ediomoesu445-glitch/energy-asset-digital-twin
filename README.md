# Energy Asset Digital Twin / Monitoring Platform

A non-commercial learning proof-of-concept (NYSC / NMDPRA) built on the Equinor
**Volve** open dataset: three modules on one dataset, plus a replay simulator
and a live dashboard.

**Live demo: <https://energy-asset-digital-twin-esu.streamlit.app/>** The first
load takes a few seconds while the app fetches its serve bundle; see
[Deploying to Streamlit Community Cloud](#deploying-to-streamlit-community-cloud)
for how that works and what it means for the dataset licence.

1. **Production forecasting**: per-well oil-rate models (Arps DCA, ARIMA,
   Prophet, XGBoost, LSTM) evaluated in two regimes against naive baselines.
2. **Drilling anomaly detection**: unsupervised scoring of the 15/9-F-9 A
   drilling log (Isolation Forest, LSTM-autoencoder, SPC charts, a stuck-pipe
   heuristic) combined into one score and a reviewable event list.
3. **Digital twin + dashboard**: well/asset state objects, a documented 0–100
   health index, a historical replay simulator, and a Streamlit + Plotly UI.

Everything here produces **investigative leads and decision support for a
human**, never automated verdicts.

---

## Data attribution and licence

This project uses the **Volve field dataset**, released by **Equinor** and the
Volve licence partners: **Equinor Energy AS** (operator), **ExxonMobil
Exploration and Production Norway AS** and **Bayerngas Norge AS**. The data is
published for research, study and teaching under Equinor's open data terms, a
**CC BY-NC-SA**-style **non-commercial** share-alike licence.

This repository is a non-commercial educational proof-of-concept. It is not
affiliated with, endorsed by, or sponsored by Equinor or the Volve licence
partners. Refer to Equinor's published licence terms for the authoritative
conditions of use.

**No dataset files are redistributed in this repository.** `data/` is gitignored
in full, the Docker image excludes it, and the two source files are mounted at
run time. One deliberate exception sits outside the repository: the serve
bundle described under [Deploying to Streamlit Community Cloud](#deploying-to-streamlit-community-cloud)
carries Volve-derived tables, so publishing a live demo is redistribution and
Equinor's non-commercial terms govern it.

**The code here is MIT-licensed**; see [`LICENSE`](LICENSE). The MIT terms
cover this repository's own source only. They do not extend to the Volve
dataset, which stays under the Equinor non-commercial terms described above.

---

## Architecture

```mermaid
flowchart TB
    subgraph SRC["Source data (never committed)"]
        XLSX["Volve production data.xlsx<br/>15,634 rows · 7 wellbores · 2007-2016"]
        CSV["F-9 A WITSML export<br/>419,747 rows · 237 curves · 19 days"]
    end

    subgraph ING["src/ingestion"]
        LOAD["production.py · drilling.py<br/>schema-strict, unit-aware headers"]
        WH[("DuckDB warehouse<br/>wells · daily_production<br/>monthly_production · drilling_timeseries")]
    end

    subgraph FEAT["src/features"]
        SPLIT["splits.py: chronological, per well"]
        LAGS["lags.py: shift-before-window"]
        SCALE["scaling.py: fit on train only"]
        QUAL["quality.py: physical masking,<br/>zero-as-missing sensors"]
    end

    subgraph MOD["Models"]
        FC["src/forecasting<br/>Arps · ARIMA · Prophet · XGBoost · LSTM<br/>+ persistence / last-value baselines"]
        AN["src/anomaly<br/>IsolationForest · LSTM-AE · SPC<br/>+ stuck-pipe signature"]
    end

    subgraph RUN["Runtime"]
        TWIN["src/twin<br/>Well · Asset · health index 0-100"]
        STREAM["src/streaming<br/>replay engine · publisher protocol"]
        APP["app/: Streamlit + Plotly"]
    end

    XLSX --> LOAD
    CSV --> LOAD
    LOAD --> WH
    WH --> SPLIT & QUAL
    SPLIT --> LAGS --> SCALE
    SCALE --> FC
    QUAL --> AN
    FC -- "saved model + metrics" --> TWIN
    AN -- "scores + events" --> TWIN
    WH --> STREAM
    STREAM -- "ticks" --> TWIN
    TWIN --> APP
    STREAM --> APP
```

The `streaming` layer talks to consumers through a two-method publisher
protocol (`publish` / `close`), so an MQTT or Redis transport can replace the
in-process one without changing the engine or any caller.

---

## Getting the data

Two files are needed. Put both in `data/raw/`.

| File | Size | Used by |
|---|---|---|
| `Volve production data.xlsx` | ~2.3 MB | forecasting, twin, dashboard |
| `Norway-NA-15_47_9-F-9 A time.csv` | ~427 MB | anomaly detection |

**Primary source: Equinor's Volve data portal.** Register at
<https://discovery.equinor.com/> (formerly `data.equinor.com`) and accept the
licence terms. The production workbook is under *Volve → Production data*; the
drilling logs are under *Volve → Well logs / Real-time drilling data* for
well 15/9-F-9 A.

**Mirrors.** The production workbook is widely mirrored, e.g. on Kaggle
(search "Volve production data") and in various GitHub teaching repositories.
The F-9 A WITSML-to-CSV export used here comes from Tunkiel's published
conversion of the Equinor real-time drilling data. Mirrors are convenience
copies; **the Equinor licence still governs**, and you should confirm any
mirror states it.

Filenames are not hardcoded. If yours differ, edit `config.toml`:

```toml
[production]
filename = "Volve production data.xlsx"

[drilling]
filename = "Norway-NA-15_47_9-F-9 A time.csv"
```

---

## Setup

Requires **Python 3.14** (3.12 also works; the Docker image uses 3.12).

```bash
py -3.14 -m venv .venv
```

```bash
.venv\Scripts\activate
```

```bash
pip install -r requirements.txt
```

Build the warehouse from `data/raw/`. This is the one-off ingest:

```bash
python -c "from src.ingestion.pipeline import load_all; print(load_all())"
```

Then launch the dashboard:

```bash
streamlit run app/main.py --server.port 8502
```

### Docker

```bash
docker compose up --build
```

`ingest` builds the warehouse, then `dashboard` serves on
<http://localhost:8502>. The dataset is bind-mounted read-only and never baked
into the image.

### Deploying to Streamlit Community Cloud

The dashboard is a read path. It never fits or runs a model, so a deployed copy
needs neither the 416 MB of raw exports nor the fitted models, only a 7 MB
bundle built from them.

1. Build the bundle locally, with the warehouse already ingested:

   ```bash
   python scripts/build_serve_bundle.py
   ```

   This writes `dist/serve-bundle.zip`: the warehouse's small tables, the
   drilling log already resampled to its 163,928 bins, and the saved forecast
   and anomaly artefacts. It prints each member's SHA-256. On this dataset the
   134.3 MB warehouse becomes a 7.0 MB archive, 10.0 MB unpacked.

2. Attach the archive to a GitHub Release. It cannot be committed, because the
   warehouse is past GitHub's 100 MB per-file limit and hard rule 1 keeps
   `data/` out of the repository altogether. Release assets are not commits.

3. Point the app at it, under **Manage app -> Secrets**:

   ```toml
   VOLVE_BUNDLE_URL = "https://github.com/OWNER/REPO/releases/download/TAG/serve-bundle.zip"
   VOLVE_BUNDLE_SHA256 = "the archive sha256"
   ```

4. Deploy with `app/main.py` as the entrypoint.

[`app/bootstrap.py`](app/bootstrap.py) unpacks the bundle on first run, and
does nothing on later runs or locally where the artefacts already exist.
`VOLVE_BUNDLE_SHA256` is optional, and worth setting anyway: it is the only
thing that makes the download tamper-evident.

**Why the dependencies differ.** Community Cloud searches the entrypoint's
directory before the repository root, so the deploy installs
[`app/requirements.txt`](app/requirements.txt), which holds only what the
dashboard imports at module scope. The root `requirements.txt` stays the full
training and test set. torch, keras, prophet and statsmodels never appear on
the serve path, and the documented memory ceiling starts at 690 MB, which the
full set does not fit.

**`packages.txt` takes bare package names and nothing else.** It holds one
line, `libgomp1`, the GNU OpenMP runtime that scikit-learn's manylinux wheels
link against dynamically. Community Cloud detects this file at the repository
root only, unlike the Python requirements, and pipes every line of it to
`apt-get install` through `xargs`. There is no comment syntax: a `#` header
makes apt try to install each word of the prose, and an apostrophe in it
breaks `xargs` quoting, which fails the deploy before Python starts. Keep the
explanation here, in the file that can hold one.

**Shipping the grid is what makes this viable.** Resampling 419,747 drilling
rows costs about a minute and more memory than that floor allows, and a host
that sleeps would pay it again on every wake. The resample is deterministic, so
the bundle carries its result: `load_drilling_grid` reads the stored parquet
when it exists and falls back to resampling when it does not, which is why
local development is unaffected.

> **Licence.** The bundle holds Volve-derived tables, so publishing one is
> redistribution under Equinor's non-commercial terms. Attribute Equinor and
> the Volve licence partners on the deployed app and keep it non-commercial.
> The bundle excludes `data/raw`, so the source exports are never republished.

---

## Commands

```bash
pytest
```

```bash
ruff check .
```

```bash
streamlit run app/main.py --server.port 8502
```

Port 8502 rather than Streamlit's default 8501, to avoid colliding with other
local apps.

```bash
python scripts/capture_dashboard.py
```

Regenerates both dashboard figures in `docs/images/`; add `field` or
`drilling` for just one. Starts and stops its own server on a free port, so it
leaves a running dashboard alone.

### Benchmarking: stop the dashboard first

**Timings taken while the dashboard is running are not trustworthy.** The
replay engine is caller-driven and owns no thread, but a live
`st.fragment(run_every=...)` still fires every second and calls `advance()`,
which burns a core for as long as the tab is open.

This produced a phantom regression worth recording. A refit of 15/9-F-11 was
measured at **3,747 s** against **187 s** for the same well in an earlier run,
and the slowdown went into a commit message as an unexplained 20x regression.
It was not one. Re-timed with the dashboard stopped, the same well takes
**250 s** and returns byte-identical results. Three things identify it as
measurement contamination rather than a code defect:

* the workload predicts it: F-11 has 5 rolling origins to F-14's 18, so
  5/18 x 782 s is about 217 s, bracketing both honest measurements, and no
  model of the work produces 3,747 s;
* the results were identical across all three runs, which a real 20x
  algorithmic change could not manage;
* killing the dashboard restored the timing with no code change at all.

So: `taskkill /F /IM streamlit.exe` (or stop the server) before timing
anything, and treat any figure gathered with a browser tab open as an upper
bound rather than a measurement.

---

## What the modules found

### Forecasting: read the skill score, not the R²

**Predicting "the same as yesterday" scores R² 0.86–0.92 on every well here.**
Any one-step model clears a 0.8 R² bar without containing a model at all, so
every table reports **skill against the regime's naive baseline** beside R².
Skill is the fraction of the baseline's squared error removed: 0 means no
better than naive, negative means worse.

All five producers, fitted separately (F-4 and F-5 are excluded; F-4 has zero
non-null oil across 3,327 days, F-5 has 160 producing days):

| Well | train / test | persistence R² | best 1-step | R² | **skill** |
|---|---|---|---|---|---|
| 15/9-F-12 | 2445 / 611 | 0.880 | XGBoost | 0.939 | **+0.489** |
| 15/9-F-14 | 2445 / 611 | 0.915 | LSTM | 0.916 | **+0.009** |
| 15/9-F-11 | 932 / 233 | 0.909 | LSTM *(loses to baseline)* | 0.882 | **−0.303** |
| 15/9-F-15 D | 782 / 196 | 0.856 | XGBoost | 0.959 | **+0.717** |
| 15/9-F-1 C | 597 / 149 | 0.856 | XGBoost | 0.951 | **+0.660** |

| Well | flat-line R² | best multi-step (90 d) | R² | **skill** |
|---|---|---|---|---|
| 15/9-F-12 | 0.635 | XGBoost | 0.637 | **+0.007** |
| 15/9-F-14 | 0.645 | ARIMA | 0.647 | **+0.006** |
| 15/9-F-11 | −0.978 | LSTM | −0.799 | **+0.091** |
| 15/9-F-15 D | −1.001 | Prophet | 0.453 | **+0.726** |
| 15/9-F-1 C | −1.196 | ARIMA | −0.443 | **+0.343** |

**Two wells produced real models and two did not.** F-15 D and F-1 C reach
+0.72 and +0.66 skill one step ahead and are the only wells to beat a flat line
by a meaningful margin over 90 days. On F-14 the best model beats persistence
by +0.009 (nothing), and on **F-11 no model beats persistence at all**, so its
manifest records `best_one_step: null` rather than naming a winner. The figure
shown for F-11 is the least-bad model, not a recommendation. Read the R² column
alone (0.916, 0.882) and both look excellent. That is exactly what the skill
column exists to prevent.

**The same model is not best everywhere.** XGBoost wins on F-12, F-15 D and
F-1 C, and is the *worst* model on F-14 (R² −3.84) and near-worst on F-11
(−4.07): same architecture, same features, opposite outcome. That is why
CLAUDE.md requires a separate model per well rather than one field-wide fit.

![Actual vs forecast, 15/9-F-12](docs/images/forecast_f12.png)

**Two known defects, unfixed and stated rather than buried.** The LSTM's
recursive multi-step diverges on the short-history wells (RMSE 145,770 on
F-15 D and 3.49 × 10⁹ on F-1 C) because a small positive bias in the predicted
step compounds over 90 recursions. Treat its multi-step figures as broken, not
as results. And Prophet warns that yearly seasonality is under-identified on
F-1 C's 597 training days; its one-step R² of −0.65 there reflects that.

**A fix that cost accuracy, kept anyway.** Prophet was fitting a yearly cycle
on 15/9-F-1 C's 596-day training span, below the ~730 days its own guidance
requires, and warned on every fold that the trend/seasonality decomposition was
under-identified. The yearly term is now enabled only when the training span
can identify one, decided per fit so a rolling-origin fold that has grown past
the threshold still gets it.

Disabling it made Prophet **worse** on that well: one-step R² −0.652 → −0.709,
multi-step skill +0.306 → +0.211. The unidentifiable component was helping,
which is exactly why it is not trustworthy: Prophet's warning says the split is
"unstable and dependent on the Prophet/Stan version", so a gain resting on it
could invert on a library upgrade. Prophet is not the best model on F-1 C in
either regime, so no conclusion moves. Tuning around the loss (a larger
changepoint prior, a shorter identifiable cycle) was not attempted, because
choosing those against the hold-out is the error this project is built to
avoid.

Where multi-step is weak the cause is distribution shift, not leakage: F-12
declines 78% between train and test and tree models cannot extrapolate below
their training range. The leakage guards are asserted by test.

### Anomaly detection: unfamiliar is not the same as wrong

Two of the eight requested channels (standpipe pressure, surface torque) exist
for only 15.7% of the log, in 12 contiguous blocks, so detection runs in two
tiers. Flags are confined to on-bottom rotary drilling, the regime the
detectors were trained on; scored against tripping and circulating they fire
on three quarters of the log, correctly but uselessly.

![Drilling channels with flagged events](docs/images/anomaly_channels.png)

Thresholds are calibrated on a **held-out slice of normal drilling**, never on
the data each model was fitted to. That matters more than it sounds: judged on
their own fitting split both the Isolation Forest and the autoencoder hit their
1% target exactly, but on unseen normal drilling they flagged 4.21% and 33.44%
respectively, a 110× spread that made any weighted combination of them
meaningless. Calibrated, all three land within 0.15 pp of target.

Seven events survive, totalling 5.5 minutes, all during genuine drilling. The
largest reads as **a connection**: hookload dropping 107 → 70 kkgf as the
string is set in slips, RPM 103 → 0, mud flow 3,400 → 0, everything restoring
six minutes later. An operational transition, not a fault. Unsupervised
detection finds *unfamiliar*; a human decides whether unfamiliar means *wrong*.

![Top anomaly event](docs/images/anomaly_event.png)

After removing both the stale-ROP artefact and the self-graded thresholds, the
honest picture is that **there is very little on this 19-day section of hole
for these detectors to find**, and the autoencoder, once calibrated, flags
nothing at all. That is a real answer, not a failure to report one.

### Data-quality findings worth knowing

- **Zero is a missing marker** on the downhole gauges: 60.7% of F-12's
  training split. Left in, a model learns a dead sensor.
- **GOR is field-allocated, not measured per well.** On 2015-06-30 all five
  producers report GOR within 0.002% of each other. It tracks the field over
  time and cannot explain why one well differs from another.
- **11.3% of drilling bins fail physical range checks** (ROP > 500 m/h,
  negative torque). Unmasked, they are the most "anomalous" points in the file.
- **ROP is a frozen register for 91.3% of its non-null bins.** The longest run
  holds 42.780 m/h for 182.8 hours while hookload takes 18,721 distinct values
  underneath it. Every reading is inside the 0–500 m/h plausibility band, so a
  range check cannot see it; a separate staleness check is needed, and it must
  spare channels whose long runs sit at zero (pumps off, not rotating) or are
  genuinely constant (hole depth).
- 15/9-F-1 C and 15/9-F-5 appear as **both producer and injector**; they were
  converted mid-life, so the wells dimension keys on identity, not role.

![Oil share by well](docs/images/oil_share_by_well.png)

---

## Dashboard

Four panels, driven by **two independent replay clocks**: production ticks
once per well per day, drilling every ten seconds, a factor of 8,640 apart, so
no single speed makes both watchable. Each panel labels which clock it shows.

1. **Field overview**: health traffic-lights per well plus a field KPI strip.
2. **Production vs forecast**: actual against the saved model, with MAE / R² /
   skill. All five producers have a fitted model; a well without one says
   so plainly rather than rendering an empty chart.
3. **Live drilling**: Plotly gauges for hookload, standpipe pressure, surface
   torque, ROP and RPM, an anomaly banner when a bin is flagged, and a
   jump-to-event control (below) without which the banner is unreachable.
4. **Condition indicators**: water cut, GOR, uptime and health index over
   replayed time.

Auto-refresh uses `st.fragment(run_every=...)`; the sidebar carries the well
selector, independent speed and play/pause/reset per clock, and the refresh
rate. Speed is simulated seconds per real second, so one refresh covers
`speed x interval` of history however densely that stream is sampled, a day
of production is 5 ticks and a day of drilling is 8,640.

![Field overview part-way through a production replay](docs/images/dashboard_field_overview.png)

Paused about a year into the replay window, with the traffic lights doing the
job they exist for rather than showing five identical greens: 15/9-F-1 C is
capped red because it is shut in for the whole period (which is also why only
four of five wells are on stream) and 15/9-F-14 is red on a water cut of 0.95,
effectively watered out. The bar chart underneath is the same story per well,
and it is mostly water.

### Reaching an anomaly event

The banner in panel 3 cannot be found by scrubbing. Events run 3-13 bins
(30-130 seconds) inside a 19-day log, so any speed fast enough to cross the
log steps straight over them: at `1 hour / sec` one second of wall clock
covers 360 bins. Playing the full 163,928 bins slowly enough to see one would
take about 45 hours.

So the panel carries a **jump-to-event** selector, listing the seven events
from the persisted run highest score first. Choosing one and pressing **Go**
seeks the drilling clock to just before it and drops the speed to
`10 sec / sec`: real time for a ten-second bin, and the reason that preset
exists. It is reachable from a stopped clock, since jumping to an event is
how you would *start* a review rather than something you do mid-playback.

The run-up before the event is computed per jump, not fixed. After a seek the
replay renders bins `S+stride`, `S+2*stride`, ... and nothing in between, so
whether an event is shown turns on the lead's **phase** against the stride
rather than its length. A fixed six-bin lead hid that: it lands wherever the
stride divides into six, which covers every refresh rate up to 4.0 s. At 4.5 s
and slower the stride is five bins, and the fixed lead stepped over six of the
seven events; only the 13-bin one stayed visible. `event_lead_bins()` in
`app/state.py` rounds the lead up to a whole stride, which puts a frame on the
event's *first* flagged bin at all ten refresh rates the slider offers, rather
than somewhere in its tail.

A bin can be flagged on the combined score with no single detector over its
own threshold: several running warm, none crossing. The banner names that
case **combined-score only**, matching the events table, rather than reporting
`detectors: none`, which reads like a broken join.

![Live drilling panel paused on a flagged event](docs/images/dashboard_drilling_anomaly.png)

The drilling speed in that sidebar reads `10 sec / sec` because the jump set
it; the clock is paused inside event #7, one bin after its start, and the
trend beneath the gauges is the run-up the phased lead-in bought.

Both dashboard figures come from `scripts/capture_dashboard.py`, which starts
the app on a free port, replays production to a fixed date for the first, then
opens the drilling panel, jumps to the event and pauses the replay the moment
the banner renders for the second: one browser session, so the ~95 s resample
is paid once. Pass `field` or `drilling` to capture just one.

That needs a one-off `pip install playwright` and an installed Chrome or Edge;
no browser bundle is downloaded, and it is not a runtime dependency. Everything
in both figures comes from the persisted artefacts under `models/`; nothing is
refitted. Expect a few minutes: the field capture is bounded by how fast five
Plotly gauges redraw, and throughput swings by about a factor of two with load.

---

## Layout

```
config.toml          paths, filenames, replay settings; nothing is hardcoded
src/ingestion/       xlsx + WITSML CSV -> DuckDB warehouse
src/features/        chronological splits, lags/rollings, scaling, quality masks
src/forecasting/     Arps, ARIMA, Prophet, XGBoost, LSTM, baselines, evaluation
src/anomaly/         IsolationForest, LSTM-AE, SPC, stuck-pipe, combination
src/twin/            Well/Asset state, KPIs, health index
src/streaming/       replay engine, tick sources, publisher protocol, buffer
app/                 Streamlit dashboard
docs/                NMDPRA regulatory mapping, images
tests/               295 tests
data/                gitignored in full
models/              gitignored; fitted models, manifests, anomaly scores
```

---

## Regulatory context

`docs/NMDPRA_context.md` maps each module to PIA-2021-era regulatory themes and
states the **Norway → Nigeria transfer caveat**: nothing here is a
ready-to-deploy Nigerian system. Every model must be retrained on local data.

---

## Hard rules this project follows

1. Never commit anything in `data/`, or any file > 50 MB.
2. Chronological train/test splits only, never random.
3. No leakage: `BORE_GAS_VOL` and `BORE_WAT_VOL` never predict `BORE_OIL_VOL`.
4. Separate models per well.
5. Scalers and thresholds fit on the training split only.
6. Equinor and the Volve licence partners attributed; non-commercial.
7. Run the tests and show real output, never claim success.
8. No auto-commits.
