# Decision Model, Feasibility Engine & Prediction Pipeline — Implementation Plan & Requirements

## Dynamic Scheduling Demand Towards Solving the Demand-Responsive Transit System in Passenger-Specific Kolkata Bus Routes

**Primary Focus Hub:** Esplanade Bus Stop (`bus_esplanade`, 22.56503°N, 88.35072°E — **all 233 bus routes crossing or starting from Esplanade**, evaluated dynamically across the full 605-route network)  
**Illustrative Reference Example:** Route `78` (`bus_78`) + Route `3` (`bus_3`) + `AC-20` (`bus_ac20`) used only as sample test cases among the 233 Esplanade routes

---

## 1. Executive Summary

This blueprint specifies **exactly how to build, train, integrate, and verify** the decision engine and predictive models described in [PROJECT_SYNOPSIS.md](file:///d:/VS%20CODE/Final%20year%20Project/PROJECT_SYNOPSIS.md) and [PROJECT_IMPLEMENTATION_PLAN.md](file:///d:/VS%20CODE/Final%20year%20Project/PROJECT_IMPLEMENTATION_PLAN.md).

Rather than building a single opaque black-box classifier, the decision system uses a **6-stage hybrid architecture**:
1. **Deterministic Rules** enforce non-negotiable transit physics and operational limits (valid stops, directional stop order, occupancy capacity headroom, max detour <= 4.5 km).
2. **Five Specialized ML / Analytical Models** handle soft scoring, ranking, detour cost regression, impact severity, and operator-acceptance estimation—all trained on our verified datasets in [datasets/](file:///d:/VS%20CODE/Final%20year%20Project/datasets/).
3. **Human-in-the-Loop Operator Approval & Adaptive Learning** closes the feedback loop so every operator decision updates future scores and rankings.

---

## 2. System, Software & Data Requirements

### 2.1 Software & Library Requirements (`requirements.txt`)

| Component | Package / Version | Purpose in Decision Engine |
| :--- | :--- | :--- |
| **Runtime** | Python `3.11+` | Core execution runtime for training, inference, and REST API |
| **Data & Numerics** | `pandas >= 2.2`, `numpy >= 1.26` | Feature matrices, corridor aggregations, OSRM segment joins |
| **Classical ML & Clustering** | `scikit-learn >= 1.5` | `DBSCAN`, `KMeans`, `LogisticRegression`, `RandomForest`, `Ridge`, `StandardScaler`, `OneHotEncoder`, CV & metrics |
| **Gradient Boosting & Ranking** | `xgboost >= 2.0`, `lightgbm >= 4.3` | Demand scorer, feasibility classifier, detour regressor, `XGBRanker` |
| **Serialization** | `joblib >= 1.4` | Versioned model artifact export (`artifacts/v1/*.joblib`) |
| **API & Validation** | `fastapi >= 0.111`, `uvicorn >= 0.30`, `pydantic >= 2.7` | Typed request/response contracts & low-latency decision endpoints |
| **Persistence** | `sqlalchemy >= 2.0`, `psycopg2-binary >= 2.9` | Relational storage across the 13 project tables |
| **Testing** | `pytest >= 8.2`, `httpx >= 0.27` | Unit, integration, scenario, and regression testing |

### 2.2 Input Data Requirements (All Verified in Workspace)

| Input File | Records | Required Role in Model Pipeline |
| :--- | :---: | :--- |
| [routes.csv](file:///d:/VS%20CODE/Final%20year%20Project/routes.csv) | `605` | Master route registry (`route_id`, `route_name`, `mode`, `operator`) |
| [route_stops.csv](file:///d:/VS%20CODE/Final%20year%20Project/route_stops.csv) | `23,688` | Ordered stops (`direction` 0 & 1) with real OSRM `dist_km_from_prev`, `dist_km_from_start`, `travel_min_from_start` |
| [stops.csv](file:///d:/VS%20CODE/Final%20year%20Project/stops.csv) | `2,362` | Canonical stop IDs, names, and coordinates (`1,177` geocoded) |
| [stop_aliases.csv](file:///d:/VS%20CODE/Final%20year%20Project/stop_aliases.csv) | `25` | Alternate stop spelling normalization (`B.B.D. Bag` → `Dalhousie`, etc.) |
| [stop_to_stop_segments.csv](file:///d:/VS%20CODE/Final%20year%20Project/datasets/stop_to_stop_segments.csv) | `850` | Real OSRM map distances and bus travel times per consecutive segment |
| [static_route_capacity_profiles.csv](file:///d:/VS%20CODE/Final%20year%20Project/datasets/static_route_capacity_profiles.csv) | `605` | Seating/total capacity, headway, and OSRM route totals |
| [occupancy_profiles.csv](file:///d:/VS%20CODE/Final%20year%20Project/datasets/occupancy_profiles.csv) | `240` | Time-slot load assumptions (`93–99%` office peak vs. `1–6%` normal weekday) |
| [passenger_requests.csv](file:///d:/VS%20CODE/Final%20year%20Project/datasets/passenger_requests.csv) | `543` | Live/simulated request history (`request_status`, `requested_time_period`) |
| [demand_clusters.csv](file:///d:/VS%20CODE/Final%20year%20Project/datasets/demand_clusters.csv) | `228` | Training & evaluation data for **Demand Scoring Model** |
| [feasibility_results.csv](file:///d:/VS%20CODE/Final%20year%20Project/datasets/feasibility_results.csv) | `356` | Training & evaluation data for **Feasibility Prediction Model** |
| [detour_costs.csv](file:///d:/VS%20CODE/Final%20year%20Project/datasets/detour_costs.csv) | `356` | Training & evaluation data for **Detour Cost & Impact Models** |
| [operator_decisions.csv](file:///d:/VS%20CODE/Final%20year%20Project/datasets/operator_decisions.csv) | `228` | Training & evaluation data for **Candidate Ranker & Adaptive Learning** |
| [historical_demand.csv](file:///d:/VS%20CODE/Final%20year%20Project/datasets/historical_demand.csv) | `245` | Corridor prior frequencies and prior acceptance rates |
| [commuter_survey_responses.csv](file:///d:/VS%20CODE/Final%20year%20Project/datasets/commuter_survey_responses.csv) | `250` | Survey-calibrated detour distance (`1–3 km`) & delay (`5–10 min`) bounds |

### 2.3 Functional & Non-Functional Requirements

- **Explainability Requirement:** Every `Feasible` or `Not Feasible` output must emit a human-readable `acceptance_reason` or `rejection_reason` citing exact occupancy %, free seats, stop order, and detour km/min.
- **Time-Period Sensitivity Requirement:** Must distinguish **Office Time** (`93–99%` occupancy) from **Normal Time** (`1–2%` baseline occupancy) using `preferred_detour_time` and `day_type`.
- **Latency Requirement:** Single-cluster end-to-end inference (validation → clustering → scoring → feasibility → detour → ranking) must execute in **< 250 ms** using preloaded in-memory route tables and cached OSRM segment lookups.
- **No Auto-Dispatch Requirement:** The model never dispatches buses autonomously; it emits Stage-1 contact alerts and awaits operator confirmation (`Stage 2`).

---

## 3. Decision Engine & Model Execution Architecture

### 3.1 Runtime Inference Pipeline Diagram

```mermaid
flowchart TD
    REQ["Incoming Live Request (src, dst, pax, preferred_detour_time, Office/Normal)"] --> M1["Module 1: StopNormalizer & RequestValidator"]
    M1 -->|Invalid stop or pax <= 0| REJ["Return 400 / Mark Rejected"]
    M1 -->|Canonical stop_ids| M2["Module 2: Multi-Destination DemandAggregator (DBSCAN + Window Grouping)"]
    M2 --> M3["Module 3: Demand Scoring Model (XGBoost / Random Forest)"]
    M3 --> M4A["Module 4A: Hard Constraint Gates (Reachability, Dir 0/1 Order, Occupancy Capacity, Max Detour <= 4.5 km)"]
    M4A -->|Hard constraint failed| NFEAS["Mark Not Feasible + Explicit Rejection Reason"]
    M4A -->|Hard gates passed| M4B["Module 4B: Weighted Feasibility Score + LightGBM Feasibility Classifier"]
    M4B --> M5["Module 5: OSRM Detour Cost Regressor & Impact Classifier"]
    M5 --> M6["Module 6: Candidate Route Ranker, Multi-Bus Sizing & Split-Route Optimizer"]
    M6 --> S1["Stage-1 Notification: Route Feasible & Bus Contacted"]
    S1 --> OP["Operator Dashboard: Final Call (Approve N Buses / Split Route / Reject)"]
    OP --> S2["Stage-2 Notification: Bus Allotted / Declined"]
    OP --> M7["Module 7: Decision Logger & Adaptive Learning Updater"]
    M7 -.->|Updates historical_demand & triggers periodic retrain| M3
```

### 3.2 Hybrid Training & Retraining Architecture

```mermaid
flowchart LR
    CSV["Verified Training CSVs (datasets/)"] --> PREP["Feature Engineering Pipeline (sklearn ColumnTransformer)"]
    PREP --> T1["train_demand_scorer.py -> demand_scorer.joblib"]
    PREP --> T2["train_feasibility.py -> feasibility_clf.joblib"]
    PREP --> T3["train_detour_impact.py -> detour_reg.joblib + impact_clf.joblib"]
    PREP --> T4["train_ranker.py -> route_ranker.joblib"]
    T1 --> REG["Versioned Artifact Registry (artifacts/vX/)"]
    T2 --> REG
    T3 --> REG
    T4 --> REG
    REG --> API["FastAPI Inference Service"]
    API --> LOG["operator_decisions + historical_demand"]
    LOG -->|Every 50+ new operator decisions| PREP
```

### 3.3 Generalized Multi-Bus Sizing & Split-Route Decision Flow (Across All 233 Esplanade Routes)

```mermaid
flowchart TD
    C["Feasible Cluster C at Esplanade (Destinations D1..Dk, Total Pax P)"] --> DISC["Discover All Candidate Routes Crossing/Starting from Esplanade (233 Routes)"]
    DISC --> S["For Each Route Ri: Compute Free Seats = round(total_cap * (1 - occ% / 100))"]
    S --> B["Compute Single-Route Bus Count = ceil(P / max(1, free_seats))"]
    B --> CHK{"Destination Divergence Detected (Destinations Span >= 2 Branches)?"}
    CHK -->|No (Shared Corridor)| SINGLE["Evaluate N Buses of Best Single Route Ri (e.g. 2 buses of Route Ri)"]
    CHK -->|Yes (Divergent Branches)| SPLIT["Evaluate Pairwise Split-Routes (Ra + Rb) Partitioning D1..Dk by Min OSRM Detour"]
    SINGLE --> COMP["Compare Single-Route Multi-Bus vs Split-Route by Total OSRM Detour Burden & Approval Score"]
    SPLIT --> COMP
    COMP --> OP["Present Top Single-Route & Split-Route Options to Operator Dashboard"]
```

---

## 4. Detailed Module-by-Module Implementation Specification

### Module 1: Stop Normalizer & Request Validator (`engine/validator.py`)

- **Inputs:** Raw passenger payload `{source_stop, destination_stop, number_of_passengers, preferred_detour_time, requested_time_period, day_of_week}`.
- **Implementation Steps:**
  1. **Load Lookup Tables at Startup:** Build lowercase, punctuation-stripped dictionary from [stops.csv](file:///d:/VS%20CODE/Final%20year%20Project/stops.csv) and [stop_aliases.csv](file:///d:/VS%20CODE/Final%20year%20Project/stop_aliases.csv) (e.g., `"b.b.d. bagh"` / `"b. b. d. bagh"` → `bus_dalhousie`; `"karunamoyee"` → `bus_saltlake_karunamoyee`).
  2. **Validate Canonical Stops:** Resolve `source_stop_id` and `destination_stop_id`. Reject if either is unknown or `source_stop_id == destination_stop_id`.
  3. **Sanity Rules:** Enforce `1 <= number_of_passengers <= 60`, valid 24-hour `HH:MM` time, and map `preferred_detour_time` into one of the 6 `TIME_SLOTS` (`06:00-08:30`, `08:30-11:00`, `11:00-16:30`, `16:30-20:00`, `20:00-22:30`, `22:30-00:00`).
  4. **Deduplication:** Check active pending requests within a 5-minute window sharing `(source_stop_id, destination_stop_id, preferred_detour_time)` to prevent accidental double submissions.

---

### Module 2: Demand Aggregation & Multi-Destination Clustering (`engine/clustering.py`)

- **Purpose:** Group individual live requests originating from a common source hub (especially **Esplanade**) within the active rolling horizon window (`15–30 minutes`) into a single `DemandCluster` with a `destination_breakdown`.
- **Two-Tier Clustering Logic:**
  1. **Exact Corridor-Window Grouping (Primary):** Group validated requests sharing `(source_stop_id, time_window, day_type)`—producing exact clusters like `CLU_0001` (`Esplanade` → `Sealdah (6); Sodepur (8); Belgharia (6)`, `total_passengers = 20`).
  2. **Spatial-Temporal DBSCAN Merge (Feeder Merging):** For nearby pickup stops lacking enough volume individually (e.g., `Park Street` + `Esplanade` + `Chandni Market`), run `sklearn.cluster.DBSCAN(eps=0.012, min_samples=2)` on normalized features `[lat, lon, preferred_minute / 60.0 * 0.01]` so spatially proximate commuters (`~1.3 km` apart) can be merged into one detour cluster.
- **Validation Metrics:** Silhouette Score (`>= 0.50`) and corridor purity check against Esplanade feeder corridors.

---

### Module 3: Demand Scoring Model (`ml_pipeline/train_demand_scorer.py`)

- **Training Dataset:** [demand_clusters.csv](file:///d:/VS%20CODE/Final%20year%20Project/datasets/demand_clusters.csv) (`228` rows) enriched with [historical_demand.csv](file:///d:/VS%20CODE/Final%20year%20Project/datasets/historical_demand.csv) (`245` rows).
- **Feature Matrix ($X$):**
  - Numeric: `total_passengers`, `request_count`, `office_time_flag`, `historical_demand_freq`, `esplanade_hub_flag` (`1` if `source_stop_id == 'bus_esplanade'` or `'bus_esplanade'` in destinations), `unique_dest_count`, `pax_per_request_ratio`.
  - Categorical (One-Hot Encoded): `cluster_time_window`, `day_type`, `requested_time_period`.
- **Targets ($y$):**
  - **Regression Head:** `demand_score` $\in [0.15, 0.99]$ (`Ridge` baseline vs. `XGBRegressor`).
  - **Classification Head:** `priority_label` $\in \{\text{Low}, \text{Medium}, \text{High}\}$ (`LogisticRegression` baseline vs. `RandomForestClassifier` / `XGBClassifier`).
- **Training & Evaluation Protocol:**
  - `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
  - Track **Accuracy**, **Macro-F1**, **One-vs-Rest ROC-AUC** (target `>= 0.88`), and **RMSE** on `demand_score` (target `<= 0.05`).

---

### Module 4: Hybrid Feasibility Engine & Bus-Sizing Calculator (`engine/feasibility_engine.py` + `ml_pipeline/train_feasibility.py`)

This is the core decision block combining **deterministic hard constraints** with **weighted scoring + LightGBM feasibility probability**.

#### 4.1 Step-by-Step Feasibility Execution

1. **Candidate Route Discovery (All 233 Esplanade & Network Routes):**
   - Dynamically query `route_stops.csv` for **every** route crossing or originating at `source_stop_id` (such as all **233 routes serving `bus_esplanade`**) or passing within `<= 2.5 km` OSRM road distance of `source_stop_id`—with zero route-specific hardcoding.
2. **Hard Constraint Gate 1 — Reachability & Bidirectional Stop Order:**
   - Check `direction = 0` and `direction = 1` in `route_stops.csv`:
     - If both `source_stop_id` and `destination_stop_id` are on the route, verify `seq(src) < seq(dst)` in either direction `0` or `1` (`stop_order_valid = 1`).
     - If `destination_stop_id` is adjacent off-route (e.g., `Sealdah` on `bus_78` Esplanade→Sodepur), verify detour leg distance via OSRM/segments is within limit (`<= 4.5 km`).
3. **Hard Constraint Gate 2 — Time-Slot Occupancy & Seat Headroom:**
   - Lookup `(route_id, time_window, day_type)` in `occupancy_profiles.csv` (falling back to corridor/slot baseline if route not in the 20 featured profiles):
     - **Office Time:** `expected_occupancy_percent` $\in [93, 99]$ (`~100%` full).
     - **Normal Time:** `expected_occupancy_percent` $\in [1, 6]$ (`1–2%` baseline).
   - Compute available seats per bus:
     $$\text{available\_seats\_estimate} = \max\Bigl(0,\; \operatorname{round}\bigl(\text{total\_capacity} \times (1 - \text{occ\_pct}/100)\bigr)\Bigr)$$
   - Compute `capacity_fit = 1` if `available_seats_estimate >= total_passengers` else `0`.
   - Compute bus requirement:
     $$\text{buses\_needed\_estimate} = \max\left(1,\; \left\lceil \frac{\text{total\_passengers}}{\max(1, \text{available\_seats\_estimate})} \right\rceil\right)$$
4. **Hard Constraint Gate 3 — Survey-Calibrated Detour & Wait Bounds:**
   - From [commuter_survey_responses.csv](file:///d:/VS%20CODE/Final%20year%20Project/datasets/commuter_survey_responses.csv), passengers predominantly accept **`1–3 km`** diversions and **`5–10 min`** extra wait/delay.
   - Enforce hard ceiling: `estimated_detour_distance_km <= 4.5 km`.
5. **Weighted Feasibility Score + ML Feasibility Classifier:**
   - Deterministic score:
     $$\text{Feasibility Score} = 0.30 \cdot \text{RouteCompatibility} + 0.25 \cdot \text{CapacityFit} + 0.15 \cdot \text{TimeFit} + 0.15 \cdot \text{OccupancyFit} + 0.15 \cdot \text{DemandStrength}$$
   - Candidate passes rule gate iff **all hard constraints pass** AND `Feasibility Score >= 0.62`.
   - **ML Layer (`LightGBMClassifier` trained on [feasibility_results.csv](file:///d:/VS%20CODE/Final%20year%20Project/datasets/feasibility_results.csv), `356` rows: `213 Feasible`, `143 Not Feasible`):**
     - Inputs: `route_compatible`, `stop_order_valid`, `expected_occupancy_percent`, `available_seats_estimate`, `buses_needed_estimate`, `estimated_wait_time_min`, `estimated_detour_distance_km`, `estimated_detour_time_min`, `demand_score`.
     - Outputs: `ml_feasibility_prob` $\in [0, 1]$ used to flag borderline operator-viability cases and rank candidates.
     - Evaluation: Stratified 5-Fold CV **Precision, Recall, F1, Confusion Matrix** (target F1 `>= 0.92`).

---

### Module 5: OSRM Detour Cost & Impact Evaluation Engine (`engine/detour_engine.py` + `ml_pipeline/train_detour_impact.py`)

1. **OSRM Map-Backed Distance & Time Calculation:**
   - Baseline `original_route_length_km` and `original_route_time_min` are read directly from OSRM-enriched [route_stops.csv](file:///d:/VS%20CODE/Final%20year%20Project/route_stops.csv) and [stop_to_stop_segments.csv](file:///d:/VS%20CODE/Final%20year%20Project/datasets/stop_to_stop_segments.csv).
   - Detour `extra_distance_km` is computed via cached OSRM legs ([osrm_route_cache.json](file:///d:/VS%20CODE/Final%20year%20Project/scripts/osrm_route_cache.json)) or live OSRM `/route/v1/driving/` fallback:
     $$\Delta d = d(\text{branch} \to \text{detour\_stop}) + d(\text{detour\_stop} \to \text{rejoin}) - d(\text{branch} \to \text{rejoin})$$
     *(Example: `Esplanade → Sealdah (2.85 km) + Sealdah → Sodepur (16.04 km) - Esplanade → Sodepur (16.33 km) = +2.56 km`.)*
   - Detour `extra_time_min = round(extra_distance_km * 3.0 + added_stops_count * 1.2, 1)`.
2. **Cost & Penalty Computation:**
   - `occupancy_penalty = round((expected_occupancy_percent / 100.0) * 1.5, 3)`
   - `delay_penalty = round((extra_time_min / original_route_time_min) * 10.0, 3)`
   - `detour_cost_score = 0.35*extra_distance_km + 0.25*extra_time_min + 0.20*occupancy_penalty + 0.20*delay_penalty`
3. **ML Regression & Impact Models (trained on [detour_costs.csv](file:///d:/VS%20CODE/Final%20year%20Project/datasets/detour_costs.csv), `356` rows):**
   - **Detour Cost Regressor (`GradientBoostingRegressor` / `XGBRegressor`):** Predicts `detour_cost_score` when live OSRM is unavailable → evaluated via **MAE, RMSE, MAPE**.
   - **Impact Classifier (`RandomForestClassifier`):** Predicts `impact_level` $\in \{\text{Low}, \text{Moderate}, \text{High}\}$ (`Low <= 2.2`, `Moderate <= 4.5`, `High > 4.5`) → evaluated via **Accuracy, Weighted F1**.

---

### Module 6: Candidate Selection, Split-Route Sizing & Rolling Horizon Optimizer (`engine/optimizer.py` + `ml_pipeline/train_ranker.py`)

1. **Candidate Route Ranking Model (`XGBRanker` / Operator-Acceptance Logistic Scorer):**
   - Trained on joined features of `feasibility_results.csv` + `detour_costs.csv` + `operator_decisions.csv` (`228` rows, target = `1` if `Approved` or `Modified & Approved`, else `0`).
   - Ranks all feasible candidates per cluster using a composite score combining `feasibility_score`, `-detour_cost_score`, `prior_acceptance_rate` (from `historical_demand.csv`), and `ml_approval_prob`.
2. **Generalized Split-Route & Multi-Bus Optimization (Any Esplanade Route Pair):**
   - For any cluster whose `destination_breakdown` $\{D_1: n_1, \dots, D_k: n_k\}$ spans divergent corridors (or exceeds a single bus's available seats), the optimizer dynamically evaluates across **all feasible Esplanade-connected routes**:
     - **Option A — Single-Route Multi-Bus ($N$ buses of $R_i$):** For each feasible candidate $R_i$, compute $N_i = \lceil P / \text{free\_seats}(R_i) \rceil$ and the total OSRM detour cost to cover all $\{D_1 \dots D_k\}$ on $R_i$.
     - **Option B — Pairwise Split-Route ($k_A$ buses of $R_A$ + $k_B$ buses of $R_B$):** Over top feasible candidates $(R_A, R_B)$, assign each destination $D_j$ to whichever route gives the lower OSRM detour distance, compute required buses $k_A$ and $k_B$ from each subset's passenger count and route occupancy, and compare combined OSRM detour burden $\text{Cost}(R_A) + \text{Cost}(R_B)$ against Option A.
     - *(Example: for an Esplanade batch to Sealdah + Sodepur + Belgharia, the algorithm automatically compares `2 buses of Route 78` vs. `1 bus of Route 78 + 1 bus of Route 3`—and does the exact same calculation for `AC-1`, `AC-5`, `AC-12`, `AC-20`, `S-5`, `C36`, or any other Esplanade route.)*
   - Both top options are surfaced on the Operator Dashboard with exact passenger splits, bus counts, and OSRM detour cost comparison.
3. **Rolling Horizon Loop:**
   - A scheduled worker runs every **`5 minutes`** over all `pending` / un-dispatched clusters inside the active `30-minute` horizon window, updating recommendations if newly arrived requests change `total_passengers` or `buses_needed_estimate`.

---

### Module 7: Two-Stage Notifications & Adaptive Learning Loop (`engine/notifications.py` + `ml_pipeline/retrain_pipeline.py`)

1. **Stage-1 Notification (Automatic on Feasibility Pass):**
   - Sent to **Operator Dashboard** & **Passenger App**:  
     `"The route is feasible to detour and bus No. {route_name} has been contacted based on demand."`
2. **Operator Decision Endpoint (`POST /api/v1/operator/decisions`):**
   - Operator submits `{cluster_id, action, final_allocated_bus_route, secondary_allocated_route, number_of_buses_allocated, operator_reason}`.
3. **Stage-2 Notification (Triggered by Operator Action):**
   - On `Approved` / `Modified & Approved`:  
     `"Bus {final_route} ({allocation_summary}) has been allotted for your {preferred_detour_time} detour request."`
   - On `Rejected`:  
     `"Detour request at {preferred_detour_time} declined ({operator_reason}); standard schedule applies."`
4. **Adaptive Learning Feedback Update:**
   - Upserts `(source_stop_id, destination_stop_id, time_of_day, day_of_week)` in `historical_demand`:
     - Increments `request_frequency`.
     - Updates exponential moving average of `prior_acceptance_rate` (`new_rate = 0.85 * old_rate + 0.15 * approved_flag`).
     - Updates `avg_detour_cost_score`.
   - Every `50` new operator decisions, `retrain_pipeline.py` retrains `demand_scorer`, `feasibility_clf`, and `route_ranker`, logs validation metrics, and promotes new `.joblib` artifacts if F1/AUC improves or stays within `0.01` of baseline.

---

## 5. Implementation Codebase Layout & Build Sequence

```text
ml_pipeline/
├── features.py                 # Shared feature extraction & sklearn ColumnTransformer
├── train_demand_scorer.py      # Trains & evaluates Demand Scoring Model (demand_scorer.joblib)
├── train_feasibility.py        # Trains & evaluates Feasibility Classifier (feasibility_clf.joblib)
├── train_detour_impact.py      # Trains Detour Regressor & Impact Classifier
├── train_ranker.py             # Trains Operator-Acceptance Route Ranker
└── retrain_pipeline.py         # End-to-end training & artifact promotion runner

engine/
├── validator.py                # StopNormalizer + RequestValidator
├── clustering.py               # Corridor-window + DBSCAN multi-destination aggregator
├── demand_scorer.py            # Runtime Demand Scoring inference wrapper
├── feasibility_engine.py       # Hard gates + weighted score + bus sizing + LightGBM scorer
├── detour_engine.py            # OSRM cache/segment lookup + detour cost & impact calculator
├── optimizer.py                # Candidate ranker, split-route analyzer & rolling horizon loop
└── notifications.py            # Stage-1 and Stage-2 alert dispatcher

backend/
├── main.py                     # FastAPI app & lifespan loader
├── db.py                       # SQLAlchemy models for all 13 tables
├── schemas.py                  # Pydantic request/response DTOs
└── routers/                    # /requests, /pipeline, /operator, /analytics endpoints

tests/
├── test_validator.py           # Alias normalization & invalid request rejection
├── test_feasibility.py         # Office (~100%) vs Normal (1-2%) & Route 78 scenarios
├── test_detour_osrm.py         # OSRM segment sum & +2.56 km detour math
├── test_models.py              # Metric threshold assertions on 5-fold CV
└── test_api_flow.py            # End-to-end Stage-1 -> Operator -> Stage-2 -> History test
```

---

## 6. Model Evaluation Benchmarks & Acceptance Criteria

| Model / Engine Component | Dataset & Size | Primary Evaluation Metrics | Target Acceptance Gate |
| :--- | :--- | :--- | :--- |
| **Stop Normalizer & Validator** | `passenger_requests.csv` (`543` rows) + `stop_aliases.csv` (`25`) | Alias match accuracy, Invalid rejection recall | `100%` deterministic pass on unit suite |
| **Demand Scoring Model** | `demand_clusters.csv` (`228` rows) | Accuracy, Macro-F1, ROC-AUC, Score RMSE | ROC-AUC `>= 0.88`, RMSE `<= 0.06` |
| **Feasibility Engine (Hybrid)** | `feasibility_results.csv` (`356` rows) | Precision, Recall, F1, Hard-gate accuracy | F1 `>= 0.92`, `0` hard-constraint violations |
| **Detour Cost & Impact Models** | `detour_costs.csv` (`356` rows) | MAE, RMSE, MAPE (Cost); Weighted F1 (Impact) | Cost MAE `<= 0.25`, Impact F1 `>= 0.90` |
| **Candidate Ranker & Optimizer** | `operator_decisions.csv` (`228` rows) | Top-1 Accuracy, Operator Acceptance Alignment | Top-1 Alignment `>= 0.82` |
| **Generalized Esplanade Multi-Route Suite** | All `233` Esplanade routes + `CLU_0001`–`CLU_0004` | Dynamic multi-route discovery, Stage-1/Stage-2 outputs, multi-bus & split-route sizing across arbitrary routes | `100%` pass on all 233 Esplanade corridors + `4/4` sample scenarios |
