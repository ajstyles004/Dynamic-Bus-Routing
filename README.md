# Dynamic Scheduling Demand Towards Solving the Demand Responsive Transit System in the Passenger Specific Kolkata Bus Routes

An explainable, human-in-the-loop **Demand-Responsive Transit (DRT)** decision-support system tailored for **Kolkata public bus routes** anchored around the **Esplanade bus hub** (`246` Esplanade-linked routes across a `618`-route, `2,373`-stop, `23,908`-leg transit network).

Instead of autonomously hijacking buses without live GPS telemetry, the engine combines **deterministic operational constraints** (downstream stop ordering, static route capacities, and weekday peak vs. normal occupancy profiles) with a **6-model supervised ML suite**, **OSRM road detour cost estimation**, **pairwise Split-Route optimization**, **5-minute operator SLA escalation**, and **closed-loop SQLite EMA adaptive retraining**.

---

## Core Capabilities

- **Stop Normalization & Request Guard (`engine/validator.py`)**: Resolves informal Kolkata stop names across `2,373` canonical stops and `25` colloquial aliases (`stop_aliases.csv`), validates headcounts (`1–60`), maps 24-hour times into `Office Time` (`08:30–11:00`, `16:30–20:00`) vs. `Normal Time`, and blocks duplicate submissions within a `300`-second window (`HTTP 400`).
- **30-Minute Rolling Horizon & DBSCAN Clustering (`engine/rolling_horizon.py`, `engine/clustering.py`)**: Continuously merges staggered arrivals inside `[now - 5, now + 30]` minutes, expires timed-out requests, and supports spatial-temporal DBSCAN feeder clustering ($\varepsilon = 0.015$, $\text{minPts} = 2$).
- **Hybrid Feasibility Engine (`engine/feasibility_engine.py`)**: Dynamically screens up to `120` candidate routes at the pickup hub/locality, verifying `feasibility_score >= 0.62` alongside `6` hard invariants (downstream coverage within `<= 2.6 km`, seat availability against Weekday Office saturation `93%–99%` vs. Midday `1%–6%`, express arterial detour restrictions `<= 1.5 km`, and capped route detour/delay limits) while logging `LogisticRegression` feasibility probability and flagging `split_eligible` branch candidates.
- **4-Tier Map-Backed Detour Cost Engine (`engine/detour_engine.py`)**: Estimates extra road distance via same-locality lookup (`<= 0.45 km`) $\rightarrow$ `scripts/osrm_route_cache.json` $\rightarrow$ cumulative `route_stops.csv` deltas $\rightarrow$ Haversine $\times 1.25$ (with `1.35` off-corridor factor), paired with Ridge detour burden regression, Random Forest impact severity classification, and INR operating cost calculation.
- **Generalized Multi-Bus, Split-Route & Relief-Bus Optimizer (`engine/optimizer.py`)**: Compares single-route multi-bus sizing against pairwise Split-Route coordination (`Ra + Rb` partitioned by minimum downstream OSRM distance). Protects near-full peak trunk buses (`0` regular diversions) and advises dedicated depot **Relief Buses** when capacity headroom vanishes.
- **Two-Stage Notifications, 14-Table SQLite & Auto-Retraining (`engine/notifications.py`, `engine/storage.py`, `ml_pipeline/retrain_pipeline.py`)**: Dispatches Stage-1 commuter/operator alerts, tracks a `5`-minute SLA fallback timer, commits final operator decisions to a `14`-table SQLite database (`13` domain tables + `notifications`), updates corridor priors via Exponential Moving Average (`0.85 * old + 0.15 * outcome`), and runs gated retraining automatically after every `50` new operator decisions.

---

## 5-Fold Cross-Validation ML Benchmarks

Quantitative feature selection (`ml_pipeline/feature_selection.py`) removes near-zero variance columns and correlated pairs ($|r| > 0.96$), reducing `83` engineered predictors down to `36` non-redundant features across four task tables backed by `10` zero-duplicate datasets and `400` commuter survey responses:

| Task | Selected Champion Model | 5-Fold CV Performance | Acceptance Gate |
| :--- | :--- | :--- | :--- |
| **Demand Score Regression** | `XGBRegressor` (`13` features) | **RMSE:** `0.0176` \| **MAE:** `0.0093` \| **$R^2$:** `0.9927` | RMSE $\le 0.06$ |
| **Demand Priority Classifier** | `LogisticRegression` (`13` features) | **Acc:** `0.9689` \| **Macro-F1:** `0.9602` \| **ROC-AUC:** `0.9964` | ROC-AUC $\ge 0.88$ |
| **Feasibility Classifier** | `LogisticRegression` (`8` features) | **Acc:** `0.9890` \| **F1:** `0.9912` \| **ROC-AUC:** `0.9989` \| **PR-AUC:** `0.9994` | F1 $\ge 0.92$ |
| **Detour Cost Regression** | `Ridge` (`5` features) | **MAE:** `0.0065` \| **RMSE:** `0.0116` \| **MAPE:** `0.65%` \| **$R^2$:** `0.9999` | MAE $\le 0.25$ |
| **Impact Severity Classifier** | `RandomForestClassifier` (`5` features) | **Acc:** `0.9807` \| **Weighted-F1:** `0.9799` \| **ROC-AUC:** `0.9962` | Weighted-F1 $\ge 0.90$ |
| **Operator Acceptance Ranker** | `LogisticRegression` (`10` features) | **Acc:** `0.9600` \| **F1:** `0.9686` \| **ROC-AUC:** `0.9903` \| **PR-AUC:** `0.9944` | ROC-AUC $\ge 0.82$ |

---

## Repository Structure

```text
.
├── backend/
│   └── app.py                          # FastAPI REST service (9 endpoints + SLA + auto-retrain trigger)
├── engine/
│   ├── data_loader.py                  # Loads CSV network backbone, OSRM cache, and 6 .joblib models
│   ├── validator.py                    # Stop alias normalizer, slot mapper, bounds & 300s dedup guard
│   ├── clustering.py                   # OD + time-window aggregation & DBSCAN feeder merging
│   ├── rolling_horizon.py              # [now - 5, now + 30] active window & 5-min SLA watchdog
│   ├── demand_scorer.py                # XGBRegressor demand intensity & Low/Medium/High labeling
│   ├── feasibility_engine.py           # Hybrid feasibility gates, seat headroom & split_eligible flag
│   ├── detour_engine.py                # 4-tier OSRM/segment/Haversine detour km, delay, INR & impact
│   ├── optimizer.py                    # Single-Route multi-bus, Split-Route partition & Relief-Bus logic
│   ├── notifications.py                # Stage-1/Stage-2 alerts & in-memory EMA prior updates
│   ├── storage.py                      # 14-table SQLite relational store + EMA historical_demand upsert
│   └── pipeline.py                     # Unified TransitDecisionPipeline orchestrator
├── ml_pipeline/
│   ├── data_preprocessing.py           # Ingests 4 backbone CSVs + 10 datasets / live SQLite tables
│   ├── features.py                     # Domain feature engineering (headroom, ratios, segment stats)
│   ├── feature_selection.py            # VarianceThreshold + |r|>0.96 pruning + MI & RF ranking
│   ├── train_models.py                 # 5-fold CV benchmarking & serialized artifact export
│   └── retrain_pipeline.py             # 6-gate automated promotion & versioned artifact archiving
├── backbone/                           # Base Kolkata transit topology & integrated route sources
│   ├── routes.csv                      # 618 total routes (246 serving Esplanade hub)
│   ├── route_stops.csv                 # 23,908 directed OSRM-enriched route-stop legs
│   ├── stops.csv                       # 2,373 canonical stops with coordinates
│   ├── stop_aliases.csv                # 25 normalized colloquial Kolkata stop aliases
│   ├── esplanade_bus_routes_50.csv     # Expanded 50-route Esplanade integration CSV
│   └── esplanade_bus_routes_50.json    # Structured JSON Esplanade route sequences & priors
├── datasets/                           # 10 verified zero-duplicate datasets + commuter survey (400 rows)
├── artifacts/v1/                       # Trained .joblib models, selected_features.json & metrics_report.json
├── scripts/
│   ├── integrate_newdata.py            # Merges expanded 618-route / 2,373-stop catalog
│   ├── validate_datasets.py            # Primary/foreign key, domain & zero-duplicate integrity checker
│   ├── live_e2e_trace.py               # Live FastAPI + SQLite + EMA adaptive learning CLI walkthrough
│   ├── run_simulation.py               # Multi-scenario normal vs. office-peak simulation runner
│   └── osrm_route_cache.json           # Precomputed OSRM road distance pairs
├── tests/
│   ├── test_best_average_worst_cases.py
│   ├── test_decision_engine.py
│   ├── test_rolling_horizon_db_api_retrain.py
│   └── test_three_demand_scenarios.py
├── docs/
│   ├── MODEL_AND_DECISION_ENGINE_PLAN.md
│   ├── PROJECT_IMPLEMENTATION_PLAN.md
│   ├── PROJECT_SYNOPSIS.md
│   ├── ESPLANADE_DATASET_SCHEMA.md
│   └── ESPLANADE_OPERATIONAL_PLAN.md
├── presentations/
│   ├── DEMO_SIMPLE_WITH_AUDIO.pptx     # General narrated PowerPoint storyboard demo
│   └── DEMO_TECHNICAL_WITH_AUDIO.pptx  # Technical narrated architecture & ML demo
├── reports/
│   ├── Project Report.docx             # Full academic manuscript report
│   ├── Validation and Testing.docx     # Model evaluation metrics, ROC curves & heatmaps
│   ├── SYSTEM_IMPLEMENTATION_REPORT.docx # Working code listings, schema & flowcharts
│   └── VALIDATION_AND_TESTING_REPORT.ipynb # Executed evaluation & testing notebook
└── requirements.txt
```

---

## Quickstart & Verification

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Validate Datasets & Run Full Test Suite (`18 / 18` Tests)
```bash
python scripts/validate_datasets.py
python -m pytest -v
```

### 3. Run End-to-End Live CLI Traces (No Frontend Required)
```bash
python scripts/live_e2e_trace.py
python scripts/run_simulation.py
```

### 4. Retrain All 6 ML Models (Optional)
```bash
python ml_pipeline/train_models.py
```

### 5. Launch Interactive Backend API & Swagger UI (`/docs`)
```bash
uvicorn backend.app:app --reload --port 8000
```
Open **`http://127.0.0.1:8000/docs`** in a browser to submit live commuter requests, test HTTP 400 validation, inspect candidate Single-Route / Split-Route / Relief-Bus options, trigger 5-minute SLA fallback escalation, and confirm operator decisions live.

---

## FastAPI REST Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/v1/health` | Reports loaded routes (`618`), Esplanade routes (`246`), and SQLite table counts |
| `GET` | `/api/v1/stops/search?q=` | Alias-aware stop lookup across canonical stops and Kolkata synonyms |
| `POST` | `/api/v1/requests` | Validates live request, re-optimizes rolling horizon, and emits Stage-1 alerts |
| `GET` | `/api/v1/requests/{request_id}` | Returns request status, cluster ID, operator decision, and notification history |
| `POST` | `/api/v1/pipeline/cluster-and-evaluate` | Executes rolling-horizon sweep (with optional DBSCAN feeder grouping) |
| `GET` | `/api/v1/operator/recommendations` | Lists pending clusters with ranked Single-Route, Split-Route, and Relief-Bus options |
| `POST` | `/api/v1/operator/decisions` | Commits `Approved` / `Modified & Approved` / `Rejected`, updates EMA priors, triggers retrain at `50` decisions |
| `POST` | `/api/v1/operator/check-sla` | Escalates recommendations exceeding SLA timeout (`5` min default) to fallback options |
| `GET` | `/api/v1/analytics/corridors` | Aggregated operational KPIs across requests, feasibility verdicts, and approvals |

---

## Included Documentation & Presentations

- **Interactive Notebook Report:** `reports/VALIDATION_AND_TESTING_REPORT.ipynb`
- **Technical Manuscript & Testing Reports:** `reports/Project Report.docx`, `reports/Validation and Testing.docx`, `reports/SYSTEM_IMPLEMENTATION_REPORT.docx`
- **Planning & Architecture Notes:** `docs/PROJECT_SYNOPSIS.md`, `docs/PROJECT_IMPLEMENTATION_PLAN.md`, `docs/MODEL_AND_DECISION_ENGINE_PLAN.md`
- **Narrated PowerPoint Presentations:** `presentations/DEMO_SIMPLE_WITH_AUDIO.pptx`, `presentations/DEMO_TECHNICAL_WITH_AUDIO.pptx`

---

## Data Attribution & Credits

The base Kolkata bus route and stop network backbone in this project (`routes.csv`, `stops.csv`, `route_stops.csv`, and `stop_aliases.csv`) is derived from the **`data/bus/`** dataset of **[arkodeepg/calcutta-transport](https://github.com/arkodeepg/calcutta-transport)**, made available under the **[Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/)**.

### What Was Adapted & Extended Locally
- **`stop_aliases.csv`** (`25` aliases) and base bus topology (`data/bus/routes.csv`, `data/bus/stops.csv`, `data/bus/route_stops.csv`) originate from `arkodeepg/calcutta-transport`.
- Built upon upstream data locally by enriching `route_stops.csv` with precomputed/estimated OSRM stop-to-stop road distances and travel times (`scripts/enrich_route_stops_from_osrm.py`), integrating `15` expanded Esplanade/IT Park routes via `scripts/integrate_newdata.py` (`603` $\rightarrow$ `618` total routes across `2,373` stops and `23,908` directed stop legs), and pairing with primary commuter survey priors (`400` responses) and DRT operational datasets (`datasets/*.csv`).

### Upstream Sources Credited by `calcutta-transport`
- **Bus Route Catalogues:** **Kolkata Bus-O-Pedia Foundation** (private & government route catalogues) and **West Bengal Transport Corporation (WBTC)** (`wbtconline.in` city bus routes).
- **Maps, Coordinates & Place Names:** **© OpenStreetMap contributors** ([ODbL 1.0](https://www.openstreetmap.org/copyright), accessed via Overpass API, Nominatim, and Geofabrik), **GeoNames** ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), **Wikidata** ([CC0](https://creativecommons.org/publicdomain/zero/1.0/)), and **Wikipedia contributors** ([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), place alias facts).
- **Road Routing Service:** **FOSSGIS OSRM Routing Service** (`routing.openstreetmap.de`, OpenStreetMap data) used for road leg geometry and stop-to-stop travel distance/time caching.

