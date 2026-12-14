# FULL SYNOPSIS

## Dynamic Scheduling Demand Towards Solving the Demand-Responsive Transit System in Passenger-Specific Kolkata Bus Routes

**Project Type:** Demand-Responsive Transit Decision Support System  
**Core Theme:** Live passenger demand, feasibility analysis, detour estimation, and operator-assisted allocation  
**Primary Focus Area:** **Esplanade Bus Stop (`bus_esplanade`, 22.56503°N, 88.35072°E — hub of 246 Kolkata bus routes across a 618-route, 2,373-stop catalog)**  
**Prepared For:** Academic Project Synopsis

---

## 1. Abstract

The proposed project presents a hybrid demand-responsive transit framework for Kolkata bus routes, centered on **Esplanade Bus Stop (`bus_esplanade`)** and its connected corridors. The system receives live passenger requests through a mobile/web application, groups similar requests into demand clusters, scores their importance, validates route compatibility, and performs a feasibility study using static route data and time-based occupancy assumptions. Unlike fully autonomous dispatch systems, the proposed model does not directly assign buses. Instead, it generates a feasibility recommendation for the operator, who makes the final allocation decision. The framework is designed around a stop-to-stop transit structure, where route sequences, segment distances, travel times, and occupancy profiles (`~100%` during office hours vs. `1–2%` baseline during normal hours) are used to estimate whether a detour is practical and how many buses are required. The system also stores historical decisions so that future demand analysis can be improved through adaptive learning.

---

## 2. Introduction

Urban bus systems often fail to respond efficiently to changing passenger demand because fixed schedules and static routes cannot always match real-time travel needs. This becomes more visible during **office hours**, when demand rises sharply on specific corridors and occupancy reaches nearly 100%, and during **normal hours**, when the same corridor may remain underused (around 1–2% occupancy). The proposed work addresses this problem by introducing a decision-support model centered on **Esplanade Bus Stop** that studies passenger demand in real time and evaluates whether a route detour is operationally feasible.

The project is not intended to replace the bus operator. Instead, it assists the operator by analysing request clusters, comparing them with predefined route structures, estimating detour burden and bus-count requirements, and suggesting whether a particular bus route (or combination of routes) should be allocated. This human-in-the-loop design makes the system practical for an academic prototype and realistic for deployment in a stop-based transit environment without assuming live vehicle GPS telemetry.

---

## 3. Problem Statement

The core problem is that passenger demand is dynamic, but public bus allocation is mostly static. Passengers from the same source area (such as **Esplanade** or its adjacent **Park Street** feeder) may request travel simultaneously to different destinations along or adjacent to a corridor—for example, **20 office passengers** where some travel to **Sealdah**, some to **Sodepur**, and some to **Belgharia**—yet an existing route such as **Route 78 (Esplanade – Barrackpore Court)** may not always be suitable for detour or single-bus allocation depending on time-of-day occupancy. A system is therefore needed that can collect live requests with preferred detour times (`Office Time` vs. `Normal Time`), cluster multi-destination demand, study route feasibility, estimate detour cost and buses needed, notify operators and passengers in two stages, and log operator decisions for adaptive learning.

---

## 4. Objectives

1. To collect live passenger requests (source, destination, passenger count, and preferred Office/Normal detour time) through a mobile/web application.
2. To aggregate similar requests into demand clusters based on source region (anchored on **Esplanade**), destination pattern, and time window.
3. To score demand clusters according to urgency, passenger count, time period, and historical corridor trend.
4. To validate whether the request can be mapped to supported stops and routes using canonical stop and alias mappings.
5. To assess feasibility using static route, segment, occupancy, and capacity profiles rather than live bus GPS data.
6. To estimate detour distance, detour time, operational impact, and exact number of buses required.
7. To notify passengers and operators when a route is feasible (`Stage 1`) and recommend the best bus or multi-route option to the operator, who holds the final call (`Stage 2` allotment confirmation).
8. To store operator decisions and demand history for adaptive learning and future improvement.

---

## 5. Scope of the Project

The scope of the project covers **all 246 Kolkata bus routes crossing or starting from Esplanade Bus Stop (`bus_esplanade`)** (within the broader `618`-route, `2,373`-stop, `23,908`-leg network), with an emphasis on dynamic multi-route feasibility, multi-bus sizing, split-route allocation, and peak depot relief-bus advisories rather than automatic GPS preemption. *(Specific routes such as Route 78 or Route 3 are used purely as illustrative examples; the engine evaluates all feasible Esplanade corridors uniformly.)* The system assumes that route sequences, stop-to-stop segments, and capacity profiles are known in advance (`routes.csv`, `route_stops.csv`, `stops.csv`, `stop_aliases.csv`, `stop_to_stop_segments.csv`). It also assumes that occupancy is time-dependent, with **office hours** treated as near-full occupancy (`93–99%`) and **normal hours** treated as very low occupancy (`1–2%` baseline, `1–6%` range). The project is therefore suitable for operator-assisted route recommendation and bus sizing, not for automatic bus control.

---

## 6. Proposed System Overview & System Context

The proposed workflow begins with the passenger mobile application, where users submit source, destination, number of passengers, and preferred detour time (`Office Time` vs. `Normal Time`). The request enters live request collection, is normalized against stop aliases, and is grouped with similar requests from the same source corridor. Demand scoring evaluates whether the cluster is worth processing, and request validation verifies stop and route support. The feasibility engine studies whether a detour or allocation is possible using route order, stop-to-stop segment data, occupancy assumptions, and capacity constraints.

If feasible, the system sends a **Stage-1 notification** to the operator and passengers (*"The route is feasible to detour and bus No. 78 has been contacted based on demand"*). The operator reviews the recommendation, required bus count (e.g., **2 buses of Route 78**, or **1 bus of Route 78 + 1 bus of Route 3**), and makes the final decision. Upon approval, a **Stage-2 notification** informs passengers (*"Bus 78 has been allotted"*), and the outcome is persisted for adaptive learning.

### 6.1 System Context Diagram

```mermaid
flowchart LR
    P["Passengers (Mobile / Web App)"] -->|"Live request: source, dest, pax, preferred time (Office/Normal)"| SYS["Hybrid DRT Decision-Support Engine"]
    RDB["Static Kolkata Route Backbone (Esplanade Hub: 246 / 618 Routes)"] -->|"Route order & stop-to-stop segments"| SYS
    OCC["Occupancy Profiles (Office ~100% vs Normal 1-2%)"] -->|"Time-slot seat headroom"| SYS
    SYS -->|"Stage 1: Route feasible & Bus 78 contacted"| P
    SYS -->|"Feasibility, detour cost & buses needed"| OP["Bus Operators / Owners Dashboard"]
    OP -->|"Final call: Approve N buses / Split routes / Reject"| SYS
    SYS -->|"Stage 2: Bus 78 allotted confirmation"| P
    SYS -->|"Log live demand & operator outcome"| DH["Decision History & Adaptive Learning DB"]
    DH -->|"Prior acceptance rates & demand patterns"| SYS
```

---

## 7. System Architecture and Layer Logic

### 7.1 End-to-End 13-Layer Pipeline Diagram

```mermaid
flowchart TD
    L1["1. Passenger Mobile Application"] --> L2["2. Live Request Collection"]
    L2 --> L3["3. Demand Aggregation (Esplanade & Corridor Grouping)"]
    L3 --> L4["4. Demand Scoring Model"]
    L4 --> L5["5. Request Validation (Stop & Alias Verification)"]
    L5 -->|Invalid stop or count| REJ["Reject & Notify Passenger"]
    L5 -->|Valid cluster| L6["6. Feasibility Engine (Order, Occupancy, Capacity)"]
    L6 -->|Hard constraint failed| NFEAS["Mark Not Feasible & Archive Reason"]
    L6 -->|Feasible| L7["7. Candidate Route Selection & Bus Sizing"]
    L7 --> L8["8. Detour Cost Engine"]
    L8 --> L9["9. Impact Evaluation"]
    L9 --> L10["10. Rolling Horizon Optimization"]
    L10 --> L11["11. Operator Recommendation (Stage-1 Contact Notice)"]
    L11 --> L12["12. Passenger Notification (Stage-2 Allotment on Approval)"]
    L12 --> L13["13. Historical Learning Database"]
    L13 -.->|Adaptive feedback| L4
```

### 7.2 Three-Tier Technical Architecture Diagram

```mermaid
flowchart TB
    subgraph Client["Presentation Layer"]
        PA["Passenger Mobile / Web App"]
        OD["Operator Decision Dashboard"]
        NS["Two-Stage Notification Service"]
    end

    subgraph Backend["Application & Engine Layer (FastAPI — 9 REST Endpoints + 5-Min SLA)"]
        API["REST API Router"]
        AGG["Validation, Alias & Clustering Service"]
        FEA["Feasibility, Bus Sizing & Candidate Ranking"]
        DET["Detour Cost & Impact Evaluator"]
        OPT["Rolling Horizon Optimizer"]
        LOG["Decision History & Adaptive Learning"]
    end

    subgraph ML["AI / ML Analytics Layer (Python — 83 -> 36 Selected Features)"]
        M_DS["Demand Scoring Model (XGBRegressor / LogReg)"]
        M_FP["Feasibility & Impact Models (LogReg / RandomForest)"]
        M_DR["Detour Regression (Ridge) & Route Ranker (LogReg)"]
    end

    subgraph Data["Data Persistence Layer (14-Table SQLite DB / PostgreSQL-ready)"]
        RM["Route Master, Stops, Aliases & Segments"]
        OPR["Requests, Clusters, Feasibility & Detours"]
        HIST["Operator Decisions & Historical Demand"]
    end

    PA --> API
    OD --> API
    API --> NS
    API --> AGG
    AGG --> FEA
    FEA --> DET
    DET --> OPT
    OPT --> NS
    OPT --> OD
    OD --> LOG
    LOG --> NS
    LOG --> HIST
    AGG --> OPR
    FEA --> RM
    FEA --> M_DS
    DET --> M_DR
    FEA --> M_FP
    HIST --> M_DS
```

### 7.3 Role of Each Architecture Layer

1. **Passenger Mobile Application:** User interface layer where passengers submit pickup stop, destination stop, passenger count, and preferred detour time (`Office Time` vs. `Normal Time`).
2. **Live Request Collection:** Receives each submitted request, assigns a unique `request_id` and timestamp, and stores it as a live transaction.
3. **Demand Aggregation:** Groups requests sharing a pickup corridor (especially **Esplanade**), destination direction, and time window into multi-destination demand clusters.
4. **Demand Scoring Model:** Scores each cluster using passenger count, urgency, office/normal flag, route popularity, and historical patterns.
5. **Request Validation:** Checks stop validity against `stops.csv` and `stop_aliases.csv`, prevents duplicate requests, and filters invalid passenger counts.
6. **Feasibility Engine:** Verifies route order, occupancy headroom (`~100%` office vs. `1–2%` normal), wait limits, and detour bounds.
7. **Candidate Route Selection:** Ranks all feasible routes and determines multi-bus or complementary split-route requirements (e.g., `2 buses of Route 78` or `1 bus of Route 78 + 1 bus of Route 3`).
8. **Detour Cost Engine:** Estimates extra distance and extra time using `stop_to_stop_segments.csv` and compares original vs. modified route metrics.
9. **Impact Evaluation:** Quantifies delay severity and congestion burden on existing passengers.
10. **Rolling Horizon Optimization:** Periodically re-evaluates recommendations within a moving time window as new live requests arrive.
11. **Operator Recommendation:** Delivers the ranked feasibility summary and Stage-1 notification to the bus operator.
12. **Passenger Notification:** Sends Stage-1 contact alerts and Stage-2 final allotment confirmation upon operator acceptance.
13. **Historical Learning:** Logs all requests, recommendations, and operator actions for adaptive model retraining.

---

## 8. Data Requirements and Datasets

The project combines **4 existing static Kolkata route backbone files** with **10 newly generated operational & survey datasets** (each containing **400 to 1,013 records**, zero duplicate passenger requests), covering all dataset roles required by the architecture:

| # | Dataset Name | Workspace File | Records | Columns | Primary Key | Role in System |
| :---: | :--- | :--- | :---: | :---: | :--- | :--- |
| 1 | **Passenger Request Dataset** | `datasets/passenger_requests.csv` | **1,013** | 16 | `request_id` | Zero-duplicate live requests (source, dest, pax, preferred detour time, Office/Normal flag; **459** Esplanade-linked) |
| 2 | **Route Master & Stop Sequence** | `routes.csv`, `route_stops.csv`, `stops.csv`, `stop_aliases.csv` | **618** routes / **23,908** links / **2,373** stops / **25** aliases | — | `route_id` / `stop_id` | Static Kolkata bus route topology with real OpenStreetMap OSRM stop distances & bus travel times |
| 3 | **Stop-to-Stop Segment Dataset** | `datasets/stop_to_stop_segments.csv` | **850** | 12 | `segment_id` | Consecutive stop pairs with real OSRM map distance (km) and bus travel time (min) |
| 4 | **Static Route and Capacity Profile** | `datasets/static_route_capacity_profiles.csv` | **618** | 31 | `profile_route_id` | Seating/total capacity, bus number, arterial class, OSRM route length, and time across all 618 routes |
| 5 | **Occupancy Profile Dataset** | `datasets/occupancy_profiles.csv` | **480** | 13 | `profile_id` | Time-slot load assumptions across 40 routes (`93–99%` office hours vs. `1–6%` normal hours, `1–2%` baseline) |
| 6 | **Demand Cluster Dataset** | `datasets/demand_clusters.csv` | **450** | 17 | `cluster_id` | Aggregated corridor-window clusters (**202** Esplanade-linked) with `destination_breakdown` & score |
| 7 | **Feasibility Output Dataset** | `datasets/feasibility_results.csv` | **726** | 21 | `feasibility_id` | Feasibility checks (`Feasible`: 455, `Not Feasible`: 271), `buses_needed_estimate`, Stage-1 msg |
| 8 | **Detour Cost Dataset** | `datasets/detour_costs.csv` | **726** | 15 | `detour_id` | Original vs. modified OSRM map distance/time, penalties, `detour_cost_score`, and impact level |
| 9 | **Operator Decision Dataset** | `datasets/operator_decisions.csv` | **450** | 15 | `decision_id` | Final operator approvals/rejections, primary & secondary routes, bus counts, Stage-2 notices |
| 10 | **Historical Demand Dataset** | `datasets/historical_demand.csv` | **433** | 13 | `history_id` | Recurring stop-pair demand frequency, prior acceptance rates, and adaptive learning stats |
| 11 | **Commuter Survey Dataset** | `datasets/commuter_survey_responses.csv` | **400** | 29 | `response_id` | Structured commuter preferences aligned to the Google Form survey schema (28 questions, 3 sections) |

### 8.1 Commuter Survey Instrument & Parameter Calibration

To ground feasibility limits and passenger tolerance assumptions in real commuter preferences, the system incorporates the **28-question Kolkata Commuter Survey** (*Kolkata Commuter Travel Patterns and Demand-Responsive Bus Services*, [Google Form](https://docs.google.com/forms/d/e/1FAIpQLSfwA6gqFn6NLeKhG8igg9lI0U4_rnj2YbetJMFcZtWr019yAQ/viewform)):

| Survey Section | Key Survey Dimensions Captured | Direct Mapping to System Parameters |
| :--- | :--- | :--- |
| **Section 1: Commuter Profile & Route Usage** (Q1–Q6) | Bus frequency, travel purpose (`Work/office`, `Education`, etc.), start/destination locality, bus type (`State-run`, `Private`, `Mini`, `AC`), usual route number | Maps bus types to `static_route_capacity_profiles.csv` (`WBTC Non-AC`, `Private Non-AC`, `Minibus`, `AC`) and centers demand on Esplanade/Route 78 corridors |
| **Section 2: Boarding, Timing & Experience** (Q7–Q22) | Boarding/alighting stops, start time slots (`6–9 AM`, `9 AM–12 PM`, `12–4 PM`, `4–7 PM`, `7–10 PM`), travel days, group size (`1` to `5+`), wait/trip times, crowding, mode transfers | Calibrates `time_window`, `office_time_flag`, group clustering, and `occupancy_profiles.csv` (`~100%` peak crowding vs. `1–2%` normal off-peak) |
| **Section 3: DRT Diversion Tolerances** (Q23–Q31) | Willingness to use short diversions, acceptable extra in-vehicle time & wait time (`Up to 5 min`, `6–10 min`), walking tolerance, reasonable diversion distance (`< 1 km`, `1–2 km`, `2–3 km`), acceptable delay to onboard passengers | Establishes hard feasibility & detour bounds (`extra_distance_km <= 4.5 km`, typical `1–3 km` such as Route 78's `+2.56 km` OSRM detour, and `<= 10 min` passenger delay tolerance) |

*(Note: Public Google Form `viewform` URLs expose the questionnaire structure rather than private respondent submissions; [commuter_survey_responses.csv](file:///d:/VS%20CODE/Final%20year%20Project/datasets/commuter_survey_responses.csv) provides 250 schema-aligned structured records and can be replaced directly with your exported Google Sheets CSV responses.)*

### 8.2 Database Entity-Relationship (ER) Diagram

```mermaid
erDiagram
    ROUTE_MASTER ||--o{ ROUTE_STOPS : contains
    STOPS ||--o{ ROUTE_STOPS : appears_in
    STOPS ||--o{ STOP_ALIASES : normalized_by
    ROUTE_MASTER ||--o{ STOP_TO_STOP_SEGMENTS : segmented_into
    ROUTE_MASTER ||--o{ OCCUPANCY_PROFILES : has_load_profile
    DEMAND_CLUSTERS ||--o{ REQUESTS : aggregates
    DEMAND_CLUSTERS ||--o{ FEASIBILITY_RESULTS : evaluated_by
    ROUTE_MASTER ||--o{ FEASIBILITY_RESULTS : candidate_for
    FEASIBILITY_RESULTS ||--|| DETOUR_COSTS : incurs
    FEASIBILITY_RESULTS ||--o| OPERATOR_DECISIONS : leads_to
    DEMAND_CLUSTERS ||--o| OPERATOR_DECISIONS : receives_decision
    STOPS ||--o{ HISTORICAL_DEMAND : tracks_origin_dest

    ROUTE_MASTER {
        string route_id PK
        string route_name
        string mode
        string operator
        int total_capacity
    }
    STOPS {
        string stop_id PK
        string stop_name
        float lat
        float lon
    }
    STOP_ALIASES {
        string alias_id PK
        string stop_name
        string alias
    }
    ROUTE_STOPS {
        string route_stop_id PK
        string route_id FK
        int direction
        int seq
        string stop_id FK
    }
    STOP_TO_STOP_SEGMENTS {
        string segment_id PK
        string route_id FK
        string from_stop_id FK
        string to_stop_id FK
        float segment_distance_km
        float segment_travel_time_min
    }
    OCCUPANCY_PROFILES {
        string profile_id PK
        string route_id FK
        string time_slot
        string day_type
        int expected_occupancy_percent
    }
    REQUESTS {
        string request_id PK
        string source_stop_id FK
        string destination_stop_id FK
        int number_of_passengers
        string preferred_detour_time
        string requested_time_period
        string cluster_id FK
    }
    DEMAND_CLUSTERS {
        string cluster_id PK
        string source_stop_id FK
        string destination_breakdown
        int total_passengers
        float demand_score
        string priority_label
    }
    FEASIBILITY_RESULTS {
        string feasibility_id PK
        string cluster_id FK
        string route_id FK
        int buses_needed_estimate
        float feasibility_score
        string feasible_or_not
    }
    DETOUR_COSTS {
        string detour_id PK
        string feasibility_id FK
        float extra_distance_km
        float extra_time_min
        float detour_cost_score
    }
    OPERATOR_DECISIONS {
        string decision_id PK
        string cluster_id FK
        string feasibility_id FK
        string operator_approved_or_rejected
        string allocation_summary
        int number_of_buses_allocated
    }
    HISTORICAL_DEMAND {
        string history_id PK
        string source_stop_id FK
        string destination_stop_id FK
        int request_frequency
        float prior_acceptance_rate
    }
```

---

## 9. Dataset Creation Strategy

The datasets are constructed in a reproducible layered pipeline (`scripts/generate_datasets.py` and `scripts/validate_datasets.py`):

```mermaid
flowchart LR
    S1["1. Static Route & Stop Backbone (routes, stops, route_stops, aliases)"] --> S2["2. Stop-to-Stop Segments & Capacity Profiles"]
    S2 --> S3["3. Occupancy Profiles (Office ~100% vs Normal 1-2%)"]
    S1 --> S4["4. Live & Simulated Requests (Esplanade Hub Focus)"]
    S4 --> S5["5. Demand Clusters (Multi-Destination Aggregation)"]
    S2 --> S6["6. Rule + Score Feasibility & Bus Sizing"]
    S3 --> S6
    S5 --> S6
    S6 --> S7["7. Detour Costs & Impact Evaluation"]
    S7 --> S8["8. Operator Decisions (Multi-Bus / Split-Route)"]
    S8 --> S9["9. Historical Demand (Adaptive Learning Table)"]
```

This layered design avoids manual tagging of arbitrary stop pairs and ensures 100% referential and mathematical consistency across every stage.

---

## 10. Model Training Strategy

The system uses a **hybrid decision framework**: deterministic rule-based gates enforce hard constraints (stop existence, route order, capacity limits, max detour distance), while machine learning models learn soft scores, rankings, and cost/impact estimates.

| # | Model | Inputs | Output | Candidate Algorithms | Metrics |
| :---: | :--- | :--- | :--- | :--- | :--- |
| 1 | **Demand Scoring Model** | Passenger count, request time, Office/Normal flag, source/dest area, historical frequency | `demand_score` (0–1) & `priority_label` (`High`/`Medium`/`Low`) | Logistic Regression, Random Forest, XGBoost | Accuracy, F1, ROC-AUC |
| 2 | **Feasibility Prediction Model** | Route compatibility, stop order, estimated occupancy, wait time, capacity fit | `feasible_or_not` (`Feasible` / `Not Feasible`) | Rule Gate + LightGBM / Random Forest | Precision, Recall, F1 |
| 3 | **Candidate Route Ranking Model** | Detour burden, delay penalty, occupancy pressure, demand strength | `recommended_rank` across candidate routes | Weighted Multi-Criteria Scorer / `XGBRanker` | Top-1 Accuracy, Acceptance Rate |
| 4 | **Detour Cost Regression Model** | Original route length/time, added stops, segment distances, occupancy penalty | `extra_distance_km`, `extra_time_min`, `detour_cost_score` | Formula Baseline + Gradient Boosted Regressor | MAE, RMSE, MAPE |
| 5 | **Impact Prediction Model** | Extra travel time, occupancy level, corridor congestion risk | `impact_level` (`Low` / `Moderate` / `High`) | Logistic Regression / Gradient Boosting | Accuracy, Weighted F1 |

---

## 11. How the Model Predicts (Esplanade & Route 78 Walkthrough)

1. A group of **20 office passengers at Esplanade** submits live requests at the same time—for instance, **6 to Sealdah**, **8 to Sodepur**, and **6 to Belgharia**—specifying their preferred detour time (`Normal Time` at 14:15 vs. `Office Time` at 18:15).
2. The validator resolves stop aliases and groups the requests into a single demand cluster (`CLU_0001` / `CLU_0002` / `CLU_0003`) with `destination_breakdown`.
3. The Demand Scoring Model assigns a high priority score (`0.84`–`0.96`).
4. The Feasibility Engine checks candidate routes serving Esplanade (`bus_78`: Esplanade–Barrackpore Court, `bus_ac20`, `bus_3`):
   - **Normal Time (14:15 / 15:10):** Occupancy is **1–2%**, leaving ~66–70 free seats per bus. Using real OpenStreetMap (OSRM) road distances, detouring Route 78 via Sealdah adds **+2.56 km** (`2.85 + 16.04 - 16.33` km) or **+2.62 km** via Park Street (`2 × 1.31` km). The cluster is marked **Feasible**, and **Stage-1 notification** fires: *"The route is feasible to detour and bus No. 78 has been contacted based on demand."*
   - **Office Time (18:15):** Occupancy is **~98% (near 100%)**, leaving almost zero free seats on regular service, so regular detouring is flagged **Not Feasible** unless the operator deploys a reserve bus.
5. Candidate Ranking & Detour Cost Models score the options, and the Operator Dashboard displays the bus requirement (e.g., **2 buses of Route 78** or **1 bus of Route 78 + 1 bus of Route 3**).

---

## 12. Feasibility Logic

```mermaid
flowchart TD
    IN["Validated Demand Cluster + Candidate Route"] --> C1{"1. Pickup & Dest Stops Reachable on Corridor?"}
    C1 -->|No| F1["Not Feasible: Unsupported Stops"]
    C1 -->|Yes| C2{"2. Stop Order Valid (Forward or Reverse Direction)?"}
    C2 -->|No| F2["Not Feasible: Reverse Order Violation"]
    C2 -->|Yes| C3{"3. Occupancy in Slot Allows Cluster (Office ~100% vs Normal 1-2%)?"}
    C3 -->|No| F3["Not Feasible: Insufficient Seat Headroom"]
    C3 -->|Yes| C4{"4. Wait Time & Detour Cost Within Threshold (<= 4.5 km, Score >= 0.62)?"}
    C4 -->|No| F4["Not Feasible: Excessive Detour / Wait Burden"]
    C4 -->|Yes| PASS["Feasible: Stage-1 Contact Notice & Forward to Operator"]
```

$$\text{Feasibility Score} = 0.30 \cdot \text{RouteCompatibility} + 0.25 \cdot \text{CapacityFit} + 0.15 \cdot \text{TimeFit} + 0.15 \cdot \text{OccupancyFit} + 0.15 \cdot \text{DemandStrength}$$

$$\text{Detour Cost} = 0.35 \cdot \text{extra\_distance} + 0.25 \cdot \text{extra\_time} + 0.20 \cdot \text{occupancy\_penalty} + 0.20 \cdot \text{delay\_penalty}$$

---

## 13. Operator-Centric Allocation Process

The operator remains the final decision-maker. Because the system uses static route and occupancy profiles rather than live vehicle GPS feedback, the system never auto-dispatches a bus. The operator reviews the feasibility summary, requested time period, detour cost, and estimated bus requirement, and can:
- **Approve** the primary route with 1 or more buses (e.g., `2 buses of Route 78`),
- **Modify & Approve** by splitting demand across complementary routes (e.g., `1 bus of Route 78 + 1 bus of Route 3`) or deploying a reserve bus, or
- **Reject** the detour due to peak congestion or depot constraints.

Upon operator confirmation, passengers receive the **Stage-2 allotment message**, and the decision is saved to `operator_decisions.csv` and `historical_demand.csv`.

---

## 14. Technology Stack

- **Frontend:** Interactive FastAPI Swagger UI (`/docs`) + Visual Storyboards (`PRESENTATION_DEMO.html`, `*.pptx`) *(React / Flutter optional next phase)*
- **Backend:** Python FastAPI (`backend/app.py` — `9` REST endpoints, two-stage notifications, `5`-min SLA check, auto-retraining hook)
- **Database:** SQLite 3 (`engine/storage.py` — `14` relational tables: `13` seeded domain tables + `notifications`; PostgreSQL-ready)
- **Machine Learning & Data:** `pandas`, `numpy`, `scikit-learn`, `xgboost`, `lightgbm`
- **Route Utilities:** OpenStreetMap / OSRM / precomputed `stop_to_stop_segments.csv`
- **Deployment:** Docker containers behind an HTTPS reverse proxy

---

## 15. Implementation Plan (Summary)

1. Prepare static route, stop, alias, and stop-to-stop segment datasets (completed).
2. Generate and validate the 9 operational datasets (>= 228 rows each) centered on Esplanade (completed).
3. Build passenger request input flow and stop normalization service.
4. Build multi-destination demand aggregation and scoring module.
5. Implement rule + score feasibility, bus-sizing, and detour cost/impact engines.
6. Train and evaluate the 5 ML models on the prepared datasets.
7. Build operator recommendation dashboard and two-stage notification service.
8. Persist decision history and wire the adaptive learning retraining loop.
9. Execute end-to-end tests across Esplanade & Route 78 office/normal-time scenarios.

*(See [PROJECT_IMPLEMENTATION_PLAN.md](file:///d:/VS%20CODE/Final%20year%20Project/PROJECT_IMPLEMENTATION_PLAN.md) for the full 12-week engineering plan, Sequence Diagram, State Diagram, Class Diagram, Deployment Diagram, API Blueprint, and Verification Matrix.)*

---

## 16. Expected Output

- A validated **feasibility result** (`Feasible` / `Not Feasible` with explicit acceptance/rejection reasoning) for each demand cluster.
- A **ranked route & bus-count recommendation** (e.g., `2 buses of Route 78` or `1 bus of Route 78 + 1 bus of Route 3`).
- An **estimated detour cost and impact summary** (`extra_distance_km`, `extra_time_min`, `detour_cost_score`, `impact_level`).
- **Two-stage passenger & operator notifications** and an **auditable operator decision log** supporting adaptive learning.

---

## 17. Future Scope

- Integration of live GPS bus locations and real-time traffic feeds (e.g., live OSRM travel times).
- Automated onboard passenger counting (APC) or e-ticketing feeds to replace static occupancy profiles.
- Multi-corridor reinforcement learning and dynamic fleet rebalancing across additional Kolkata hubs beyond Esplanade (Howrah Station, Salt Lake Karunamoyee, Garia, Barasat).

---

## 18. Conclusion

This synopsis presents a practical, explainable **hybrid demand-responsive transit decision-support system** for passenger-specific Kolkata bus routes anchored at **Esplanade Bus Stop**. By combining live passenger request collection, multi-destination clustering, static route and stop-to-stop segment analysis, time-aware occupancy feasibility (`~100%` office vs. `1–2%` normal), detour cost estimation, and human-in-the-loop operator allocation, the architecture delivers realistic transit optimization without requiring live bus telemetry while improving continuously through decision-history learning.
