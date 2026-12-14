# Full Project Implementation Plan

## Dynamic Scheduling Demand Towards Solving the Demand-Responsive Transit System in Passenger-Specific Kolkata Bus Routes

---

## 1. Purpose & Engineering Scope

This document translates [full_project_implementation_document.docx](file:///d:/VS%20CODE/Final%20year%20Project/full_project_implementation_document.docx) and the operational workflow into an executed engineering blueprint covering **all 246 Kolkata bus routes crossing or starting from Esplanade Bus Stop (`bus_esplanade`, 22.56503°N, 88.35072°E)** across the `618`-route, `2,373`-stop catalog (with Route 78 / Route 3 used purely as illustrative sample cases). It defines the workspace layout, technology stack, `14`-table SQLite database schema, behavioral & structural diagrams, feature selection & ML training pipeline, two-stage notification & `5`-min SLA protocol, dynamic multi-bus / split-route / depot relief-bus logic, `9` FastAPI endpoints, and `18`-test verification suite.

---

## 2. Project Directory & Artifact Structure

```text
Final year Project/
├── backbone/                                   # Static Kolkata route & stop topology CSVs
│   ├── routes.csv                              # 618 static Kolkata routes (246 Esplanade hub)
│   ├── route_stops.csv                         # 23,908 ordered route-stop links with OSRM distances
│   ├── stops.csv                               # 2,373 stop definitions & coordinates
│   └── stop_aliases.csv                        # 25 canonical stop-alias mappings
├── docs/
│   ├── PROJECT_SYNOPSIS.md                     # Executive synopsis & core diagrams
│   ├── PROJECT_IMPLEMENTATION_PLAN.md          # Engineering plan & behavioral diagrams
│   └── MODEL_AND_DECISION_ENGINE_PLAN.md       # Decision engine & ML specification
├── presentations/                              # Narrated audio presentations
├── reports/                                    # Final DOCX reports & executed evaluation notebook
├── requirements.txt                            # Pinned runtime & ML dependencies
├── datasets/                                   # 10 zero-duplicate datasets (400-1,013 rows each)
│   ├── stop_to_stop_segments.csv               # 850 consecutive OSRM map stop-to-stop segments (48 routes)
│   ├── passenger_requests.csv                  # 1,013 zero-duplicate rows (459 Esplanade-linked)
│   ├── static_route_capacity_profiles.csv      # 618 rows (OSRM map totals & arterial classes)
│   ├── occupancy_profiles.csv                  # 480 rows
│   ├── demand_clusters.csv                     # 450 rows (202 Esplanade-linked)
│   ├── feasibility_results.csv                 # 726 rows
│   ├── detour_costs.csv                        # 726 rows
│   ├── operator_decisions.csv                  # 450 rows
│   ├── historical_demand.csv                   # 433 rows
│   └── commuter_survey_responses.csv           # 400 rows (aligned to Google Form survey schema)
├── ml_pipeline/                                # Preprocessing, feature selection (83->36), 5-fold CV & retrain
├── engine/                                     # Core decision engine, rolling horizon & 14-table SQLite store
├── backend/                                    # FastAPI REST service (9 endpoints + SLA + auto-retrain)
├── artifacts/v1/                               # Serialized .joblib models, selected_features & metrics_report
├── tests/                                      # Pytest verification suite (18 passing tests)
└── scripts/
    ├── fetch_osrm_distances.py                 # Real OpenStreetMap (OSRM) route & detour fetcher
    ├── enrich_route_stops_from_osrm.py         # Populates route_stops.csv with OSRM distances & bus times
    ├── generate_datasets.py                    # Reproducible zero-duplicate dataset generator
    ├── validate_datasets.py                    # Integrity & domain scenario verifier
    └── run_simulation.py                       # End-to-end live simulation runner
```

*(Application modules built in Phases 2–5: `backend/`, `ml_pipeline/`, `frontend_passenger/`, `frontend_operator/`, `tests/`.)*

---

## 3. Recommended Technology Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Backend API** | Python 3.11+, FastAPI, Pydantic, Uvicorn | `9` REST API endpoints (`/requests`, `/recommendations`, `/decisions`, `/check-sla`, `/analytics`, `/health`) |
| **Database** | SQLite 3 (`engine/storage.py`, PostgreSQL-ready) | Relational persistence across **14 tables** (`13` seeded domain tables + `notifications` event table) with live EMA priors & FK integrity |
| **AI / Analytics** | Pandas, NumPy, Scikit-Learn, XGBoost / LightGBM, Joblib | Cleaning, multi-destination clustering, demand scoring, detour regression, adaptive retraining |
| **Passenger UI** | React / Next.js (or Flutter Web/Mobile) | Live trip submission (including Office vs. Normal detour time) and Stage-1/Stage-2 alerts |
| **Operator Dashboard** | React + Tailwind + Leaflet / Recharts | Ranked detour queue, bus-count calculator (`2x Route 78` or `1x 78 + 1x 3`), final approval controls |
| **Testing & CI** | Pytest, HTTPX TestClient, `validate_datasets.py` | Unit, integration, ML metric regression, and Route 78 scenario verification |

---

## 4. Detailed System & Behavioral Diagrams

### 4.1 End-to-End Sequence Diagram (Live Request, Two-Stage Notification & Multi-Bus Allocation)

```mermaid
sequenceDiagram
    autonumber
    actor P as Passengers (e.g. 20 at Esplanade)
    participant UI as Passenger App
    participant API as FastAPI Backend
    participant VAL as Normalizer & Validator
    participant CLU as Clustering & Demand Scorer
    participant FEA as Feasibility & Bus Sizing Engine
    participant DB as SQLite 14-Table DB
    actor OP as Bus Operators (All Esplanade Routes)
    participant OUI as Operator Dashboard / SLA

    P->>UI: Submit live request (Esplanade to Destinations D1..Dk + Office/Normal time)
    UI->>API: POST /api/v1/requests
    API->>VAL: Resolve stop aliases and validate passenger count
    alt Invalid stop or passenger count
        VAL-->>API: Validation Failed
        API->>DB: Store request_status = rejected
        API-->>UI: 400 Invalid Stop or Request
        UI-->>P: Show validation error
    else Valid demand
        VAL-->>API: Canonical stop_ids verified
        API->>DB: Save request_status = pending
        API->>CLU: Aggregate source-to-multi-destination demand and score priority
        CLU->>DB: Upsert demand_clusters (destination_breakdown, demand_score)
        CLU->>FEA: Evaluate all feasible Esplanade routes (246 routes crossing/starting at Esplanade)
        FEA->>DB: Fetch static_route_capacity_profiles and occupancy_profiles
        FEA->>FEA: Check Office (~100%) vs Normal (1-2%) load, OSRM detour cost & split-route options
        FEA->>DB: Save feasibility_results and detour_costs
        FEA-->>OUI: Stage-1 Notify Operator: Feasible route(s) + single-route vs split-route bus counts
        FEA-->>UI: Stage-1 Notify Passengers: Route feasible and best candidate Bus contacted
        OP->>OUI: Review demand, requested time, and bus sizing (e.g. 2x Route A or 1x Route A + 1x Route B)
        OP->>OUI: Submit Approved / Modified & Approved / Rejected
        OUI->>API: POST /api/v1/operator/decisions
        API->>DB: Save operator_decisions and update historical_demand (Adaptive Learning)
        API-->>UI: Stage-2 Notify Passengers: Allotted Bus(es) / Split Routes confirmed or declined
    end
```

### 4.2 Feasibility, Occupancy & Bus-Sizing Decision Flowchart

```mermaid
flowchart TD
    IN["Input: Demand Cluster (Source, Multi-Destinations, Preferred Time, Pax)"] --> HC1{"1. Source & Destinations on Supported Corridor?"}
    HC1 -->|No| FAIL1["Not Feasible: Outside Supported Corridor"]
    HC1 -->|Yes| HC2{"2. Stop Order Valid (src_seq < dst_seq)?"}
    HC2 -->|No| FAIL2["Not Feasible: Reverse Stop Order"]
    HC2 -->|Yes| TIME{"3. Requested Time Period?"}
    TIME -->|Office Time| OCC1["Lookup Occupancy: 93% - 99% (~100% Full)"]
    TIME -->|Normal Time| OCC2["Lookup Occupancy: 1% - 2% Baseline (1% - 6%)"]
    OCC1 --> CAP["Compute Available Seats & Buses Needed"]
    OCC2 --> CAP
    CAP --> HC3{"4. Seat Headroom >= Cluster Pax (or Reserve Bus Allowed)?"}
    HC3 -->|No| FAIL3["Not Feasible on Regular Service (Escalate Reserve Check)"]
    HC3 -->|Yes| DET["Compute Detour Distance, Extra Time & Cost Score"]
    DET --> HC4{"5. Extra Distance <= 4.5 km & Feasibility Score >= 0.62?"}
    HC4 -->|No| FAIL4["Not Feasible: Excessive Detour or Low Score"]
    HC4 -->|Yes| SIZE["Estimate Multi-Bus / Split-Route Options (e.g. 2x Route 78 or 1x 78 + 1x 3)"]
    SIZE --> STAGE1["Stage-1 Notify Operator & Passengers: Route Feasible, Bus 78 Contacted"]
    STAGE1 --> OP{"Operator Final Call at Requested Time?"}
    OP -->|Accepts| STAGE2A["Stage-2 Notify Passengers: Bus 78 Allotted + Log History"]
    OP -->|Rejects| STAGE2B["Notify Passengers Request Declined + Log History"]
```

### 4.3 Request & Recommendation Lifecycle State Diagram

```mermaid
stateDiagram-v2
    [*] --> Pending : Passenger submits live request (with Office/Normal time)
    Pending --> Rejected : Validation fails (invalid stop or pax <= 0)
    Pending --> Validated : Canonical stops and time period verified
    Validated --> Clustered : Aggregated into multi-destination cluster
    Clustered --> FeasibilityEvaluated : Occupancy, detour cost & buses needed computed
    FeasibilityEvaluated --> NotFeasible : Hard constraints failed (e.g. ~100% office peak)
    FeasibilityEvaluated --> Stage1Contacted : Route feasible & Bus 78 contacted (Operator + Passenger notified)
    Stage1Contacted --> Approved : Operator approves single/multi-bus allocation (e.g. 2x Route 78)
    Stage1Contacted --> ModifiedAndApproved : Operator allocates split routes (e.g. 1x Route 78 + 1x Route 3)
    Stage1Contacted --> OperatorRejected : Operator declines detour at requested time
    Approved --> Stage2Allotted : Passenger notified "Bus 78 has been allotted"
    ModifiedAndApproved --> Stage2Allotted : Passenger notified of split-route allotment
    Stage2Allotted --> LoggedToHistory : Adaptive learning updates historical_demand
    OperatorRejected --> LoggedToHistory : Adaptive learning updates acceptance rates
    NotFeasible --> LoggedToHistory : Archive peak/corridor bottleneck diagnostics
    LoggedToHistory --> [*]
```

### 4.4 Backend Service & Domain Class Diagram

```mermaid
classDiagram
    class StopNormalizer {
        +dict alias_map
        +dict stop_master
        +normalize(raw_stop_name) str
        +validate_pair(src_id, dst_id) bool
    }

    class DemandAggregator {
        +int window_minutes
        +cluster_requests(requests) list~DemandCluster~
        +summarize_destinations(cluster) str
        +score_cluster(cluster, hist_df) float
    }

    class FeasibilityEngine {
        +float min_threshold
        +float max_detour_km
        +lookup_occupancy(route_id, time_slot, day_type) int
        +estimate_buses_needed(total_pax, avail_seats) int
        +evaluate(cluster) list~FeasibilityResult~
    }

    class DetourCostEngine {
        +float w_dist
        +float w_time
        +float w_occ
        +float w_delay
        +estimate_detour(route, src_id, dst_id) DetourCost
        +evaluate_impact(detour_cost) str
    }

    class NotificationService {
        +send_stage1_feasible_contact(cluster, route_name) void
        +send_stage2_allotment(cluster, allocation_summary) void
    }

    class DecisionHistoryService {
        +record_decision(rec_id, action, primary_route, secondary_route, buses, reason) OperatorDecision
        +update_adaptive_learning(decision) void
    }

    StopNormalizer --> DemandAggregator : feeds clean requests
    DemandAggregator --> FeasibilityEngine : passes multi-destination clusters
    FeasibilityEngine --> DetourCostEngine : computes detour cost
    FeasibilityEngine --> NotificationService : triggers Stage-1 alert
    NotificationService --> DecisionHistoryService : triggers Stage-2 after operator call
```

### 4.5 Deployment Architecture Diagram

```mermaid
flowchart TB
    Users["Passengers & Bus Operators"] --> GW["HTTPS Reverse Proxy / API Gateway (Nginx)"]
    GW --> PFE["Passenger Web / Mobile App"]
    GW --> OFE["Operator Approval Dashboard"]
    GW --> API["FastAPI Backend Service (Uvicorn Workers)"]
    API --> WORKER["ML & Adaptive Learning Worker (Scikit-Learn / XGBoost)"]
    API --> NOTIF["Two-Stage Push / SMS Notification Worker"]
    API --> SQL[("14-Table SQLite DB (PostgreSQL-ready)")]
    WORKER --> SQL
    WORKER --> REG["Versioned Model Artifact Store (artifacts/v1 & v1_revK)"]
    SQL --> RETRAIN["50-Decision Auto-Retraining Pipeline (6 Gates)"]
    RETRAIN --> REG
```

### 4.6 Phased Implementation Roadmap

```mermaid
flowchart LR
    P1["Phase 1 (Weeks 1-2): Static Backbone & 9 Operational Datasets"] --> P2["Phase 2 (Weeks 3-4): Normalization, Clustering & Demand Scoring"]
    P2 --> P3["Phase 3 (Weeks 5-6): Feasibility, Bus Sizing & Detour Cost Engine"]
    P3 --> P4["Phase 4 (Weeks 7-8): PostgreSQL Schema, FastAPI & Two-Stage Alerts"]
    P4 --> P5["Phase 5 (Weeks 9-10): Passenger App & Operator Approval Dashboard"]
    P5 --> P6["Phase 6 (Weeks 11-12): Adaptive Learning Verification & Deployment"]
```

---

## 5. Database Implementation Specification

All 12 tables (the 11 core tables from [full_project_implementation_document.docx](file:///d:/VS%20CODE/Final%20year%20Project/full_project_implementation_document.docx) plus `stop_to_stop_segments` from the synopsis) map directly to the backbone CSVs and the 9 generated operational datasets:

| # | Table Name | Primary Key | Foreign Keys | Source File |
| :---: | :--- | :--- | :--- | :--- |
| 1 | `route_master` | `route_id` | — | `routes.csv` + `datasets/static_route_capacity_profiles.csv` |
| 2 | `stops` | `stop_id` | — | `stops.csv` |
| 3 | `route_stops` | `route_stop_id` | `route_id`, `stop_id` | `route_stops.csv` |
| 4 | `stop_aliases` | `alias_id` | `stop_name` | `stop_aliases.csv` |
| 5 | `stop_to_stop_segments` | `segment_id` | `route_id`, `from_stop_id`, `to_stop_id` | `datasets/stop_to_stop_segments.csv` |
| 6 | `occupancy_profiles` | `profile_id` | `route_id` | `datasets/occupancy_profiles.csv` |
| 7 | `requests` | `request_id` | `source_stop_id`, `destination_stop_id`, `cluster_id` | `datasets/passenger_requests.csv` |
| 8 | `demand_clusters` | `cluster_id` | `source_stop_id`, `destination_stop_id` | `datasets/demand_clusters.csv` |
| 9 | `feasibility_results` | `feasibility_id` | `cluster_id`, `route_id` | `datasets/feasibility_results.csv` |
| 10 | `detour_costs` | `detour_id` | `feasibility_id`, `cluster_id`, `route_id` | `datasets/detour_costs.csv` |
| 11 | `operator_decisions` | `decision_id` | `cluster_id`, `feasibility_id` | `datasets/operator_decisions.csv` |
| 12 | `historical_demand` | `history_id` | `source_stop_id`, `destination_stop_id`, `recommended_route_id` | `datasets/historical_demand.csv` |
| 13 | `commuter_survey_responses` | `response_id` | — | `datasets/commuter_survey_responses.csv` (Google Form schema) |
| 14 | `notifications` | `notification_id` | `cluster_id`, `request_id` | Stage-1 Contact, SLA Escalation & Stage-2 Allotment event stream |

---

## 6. REST API Endpoints Blueprint (`backend/app.py` — 9 Implemented Endpoints)

| Method | Endpoint | Responsibility |
| :--- | :--- | :--- |
| `GET` | `/api/v1/health` | Report total routes (`618`), Esplanade routes (`246`), and row counts across all 14 SQLite tables |
| `GET` | `/api/v1/stops/search?q=...` | Autocomplete stops using canonical names + `stop_aliases.csv` |
| `POST` | `/api/v1/requests` | Submit live request (`source`, `destination`, `passengers`, `preferred_detour_time`, `office_or_normal_time`) & trigger Stage-1 alert |
| `GET` | `/api/v1/requests/{request_id}` | Fetch live status, cluster assignment, operator decision, and Stage-1/Stage-2 notification history |
| `POST` | `/api/v1/pipeline/cluster-and-evaluate` | Group requests by source/window (with optional DBSCAN feeder merge), compute feasibility, detour cost & fire Stage-1 alerts |
| `GET` | `/api/v1/operator/recommendations` | Fetch ranked pending recommendations (Single-Route, Split-Route & peak Depot Relief-Bus options) |
| `POST` | `/api/v1/operator/decisions` | Record `Approved`, `Modified & Approved`, or `Rejected`; fire Stage-2 notice, update SQLite `historical_demand` EMA & trigger auto-retrain at `50` decisions |
| `POST` | `/api/v1/operator/check-sla` | Escalate unacknowledged operator recommendations beyond `sla_minutes` (`5` min default) to backup option |
| `GET` | `/api/v1/analytics/corridors` | Return recurring OD patterns, feasibility breakdowns, and approval telemetry |

---

## 7. AI / ML Training & Adaptive Learning Plan

### 7.1 Data Cleaning & Feature Engineering Pipeline
1. **Stop Normalization:** Lowercase trimming and lookup against `stop_aliases.csv` (`B. B. D. Bagh` -> `Dalhousie`, `Airport Gate 1` -> `Airport 1no`, etc.).
2. **Sanity Filtering:** Reject requests with missing stops, identical origin/destination, or `number_of_passengers <= 0`; standardize timestamps to `YYYY-MM-DD HH:MM`.
3. **Engineered Features:**
   - Spatial & Corridor: `source_stop_id`, `destination_stop_id`, `destination_breakdown`, `route_compatible`, `stop_order_valid`.
   - Time & Occupancy: `requested_time_period` (`Office Time` vs. `Normal Time`), `preferred_detour_time`, `expected_occupancy_percent` (93–99% vs. 1–2% baseline), `available_seats_estimate`, `buses_needed_estimate`.
   - Adaptive History: `historical_demand_freq`, `prior_acceptance_rate`, `avg_detour_cost_score`.

### 7.2 Model Suite & Baselines

| Task | Baseline Model | Advanced Model | Target / Label | Validation Strategy |
| :--- | :--- | :--- | :--- | :--- |
| **Demand Scoring** | Logistic Regression / Ridge | XGBoost / Random Forest | `priority_label` (`High`/`Medium`/`Low`) & `demand_score` | Stratified 5-Fold CV (F1, ROC-AUC) |
| **Multi-Dest Clustering** | Corridor + Time-Window Grouping | DBSCAN / K-Means on lat/lon + hour | `cluster_id` + `destination_breakdown` | Silhouette Score + Corridor Purity |
| **Feasibility Prediction** | Hard Constraints + Weighted Score | LightGBM Classifier | `feasible_or_not` | Precision, Recall, F1, Confusion Matrix |
| **Detour Cost Estimation** | Formula (`0.35*d + 0.25*t + 0.20*occ + 0.20*del`) | Gradient Boosted Regressor | `detour_cost_score` | MAE, RMSE, MAPE |
| **Candidate Ranking** | Weighted Multi-Criteria Score | Learning-to-Rank (`XGBRanker`) | `recommended_rank` | Top-1 Accuracy, Operator Acceptance Rate |

---

## 8. Testing & Verification Matrix (Including Esplanade & Route 78 Scenarios)

| Test Category | Scenario / Target | Expected Outcome | Verification Record |
| :--- | :--- | :--- | :--- |
| **Scenario A (Flagship)** | 20 office commuters at **Esplanade** -> Sealdah (6), Sodepur (8), Belgharia (6) during **Normal Time (14:15)** | 1–2% occupancy -> Feasible; Stage-1 notifies *"Bus No. 78 contacted"*; Operator allots **1 bus of Route 78 + 1 bus of Route 3** | `CLU_0001` in `demand_clusters.csv` & `operator_decisions.csv` |
| **Scenario B (Flagship)** | 20 commuters at **Esplanade** -> Sodepur (9), Belgharia (7), Sealdah (4) during **Normal Time (15:10)** | 1–2% occupancy -> Feasible; Operator allots **2 buses of Route 78**; Stage-2 confirms allotment | `CLU_0002` in `demand_clusters.csv` & `operator_decisions.csv` |
| **Scenario C (Flagship)** | 20 commuters at **Esplanade** -> Sealdah/Sodepur/Belgharia during **Office Time (18:15)** | ~98% occupancy -> Regular Route 78 & AC-20 near full; Rejected unless spare reserve bus assigned | `CLU_0003` in `demand_clusters.csv` & `operator_decisions.csv` |
| **Scenario D (Feeder)** | 20 commuters at **Park Street** (Esplanade feeder) -> Sealdah/Sodepur/Belgharia during **Normal Time (14:45)** | 1–2% occupancy -> Feasible via +2.62 km OSRM map detour; Operator allots **2 buses of Route 78** | `CLU_0004` in `demand_clusters.csv` & `operator_decisions.csv` |
| **Unit Test** | Stop alias resolution (`B.B.D. Bag`, `Karunamoyee`) & invalid stop / `pax = 0` | Valid aliases resolve cleanly; invalid requests marked `rejected` | `passenger_requests.csv` (`rejected`: 10) |
| **Data Integrity** | All 10 datasets in `datasets/` (>= 200 rows each) | Unique PKs, 100% FK integrity, exact cluster sums & detour arithmetic | `python scripts/validate_datasets.py` |

---

## 9. Phased Execution Schedule (12-Week Plan)

| Phase | Duration | Key Deliverables | Exit Criteria |
| :--- | :---: | :--- | :--- |
| **Phase 1: Data Backbone & Operational Datasets** | Weeks 1–2 | Static CSV audit, `generate_datasets.py`, 10 datasets (228–850 rows each) + OSRM map distances, `validate_datasets.py` | All 10 datasets >= 200 rows & Esplanade/Route 78 scenarios verified |
| **Phase 2: Preprocessing & ML Demand Scoring** | Weeks 3–4 | Stop normalizer, source-to-multi-destination clustering, demand scoring model | ROC-AUC >= 0.85 on validation split |
| **Phase 3: Feasibility, Bus Sizing & Detour Engine** | Weeks 5–6 | Office (~100%) vs. Normal (1–2%) feasibility checks, detour cost engine, multi-bus estimator | Flagship Scenarios A–C pass deterministically |
| **Phase 4: Database, API & Two-Stage Alerts** | Weeks 7–8 | PostgreSQL DDL migrations, CSV seed loader, REST APIs, Stage-1 & Stage-2 notification hooks | Full API integration suite passes via Pytest |
| **Phase 5: Frontend Interfaces** | Weeks 9–10 | Passenger request app (with Office/Normal time picker) + Operator approval dashboard | End-to-end UI-to-DB workflow demo ready |
| **Phase 6: Adaptive Learning, Evaluation & Deployment** | Weeks 11–12 | Containerized deployment (Docker), decision-history retraining loop, final report & viva defense | Live demo + adaptive learning loop verified |
