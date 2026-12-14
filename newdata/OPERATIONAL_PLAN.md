# Hybrid Demand-Responsive Transit (DRT) — Operational Workflow & Engineering Plan

> **Scope:** Structured architectural plan, technical evaluation, and engineering recommendations for the 10-step live passenger demand, feasibility assessment, operator-in-the-loop approval, time-dependent fleet allocation, and adaptive learning workflow—aligned with the [50-route Esplanade dataset](file:///c:/Users/utsab/OneDrive/Desktop/brt/data/esplanade_bus_routes_50.csv) and the project methodology.

---

## 1. Executive Summary & Architectural Opinion

Your 10-step operational plan bridges the most critical gap between academic DRT optimization and real-world Kolkata transit operations: **operator governance and time-of-day capacity realism**.

### Key Strengths of This Plan
1. **Operator-in-the-Loop Confirmation (Steps 7–8):** Unlike idealized models that assume buses automatically follow algorithmic detours, introducing an explicit *contact → accept/reject → allot* handshake reflects how WBTC depots and private bus syndicates (`bus malik` / route operators) actually operate in Kolkata.
2. **Time-Slot Occupancy Awareness (Step 9):** Recognizing that office-hour buses run near 95–100% occupancy while off-peak/normal hours can drop to very low load factors prevents the optimizer from recommending impossible or harmful peak-hour detours—and turns underutilized off-peak capacity into viable demand-responsive service.
3. **Existing-Route Matching + Multi-Bus Allocation (Steps 5 & 9):** Evaluating *both* whether an existing route already connects the requested OD pairs natively *and* whether 1 or more buses across one or multiple routes are needed prevents unnecessary detours while handling larger group clusters (e.g., 20 office commuters).

### Critical Engineering Challenges to Address
1. **Detour Geometry vs. Hard Bounds (Route 78 Case Study):** In the Esplanade dataset, Route `78` (`RT_001`) runs north via C.R. Avenue (`Esplanade → Chandni Chowk → M.G. Road → Girish Park → Shyambazar → Dunlop → Belghoria → Sodepur → Barrackpore Court`). Diverting `78` to **Park Street** and **Sealdah** and back to **Shyambazar** adds ~4–5.5 km and significant arterial congestion delay—often exceeding a normal fixed-route detour cap ($H_b = 10\text{ min}$) unless handled via **existing-route matching** (e.g., Route `230` / `RT_030`, which *already* serves `Park Street → Moulali → Sealdah → Shyambazar → Dunlop → Belghoria`), **dedicated off-peak/relief tripper dispatch**, or **multi-route splitting**.
2. **Peak-Hour Capacity Paradox:** When regular buses are at ~100% occupancy during office peak, a *live* detour cannot absorb 20 extra passengers. Therefore, the architecture should support **Advance / Scheduled Group Requests** (e.g., 30–120 minutes ahead for office dispersal) alongside **Instant Live Requests** (primarily viable in off-peak/shoulder periods or for spare-capacity buses).
3. **Operator Response SLA:** Waiting indefinitely for an operator reply stalls live passengers. The notification layer needs a strict response timeout (e.g., 2–5 minutes for live requests) with automatic fallback to secondary candidate routes.

---

## 2. End-to-End 10-Step Operational Plan

### Visual Workflow (Two-Stage Decision + Operator Handshake)

```mermaid
flowchart TD
    U["1. Passenger Submits Live Request (Origin, Dest, Count, Time Window)"] --> API["2. Request Validation & Demand Engine"]
    API --> AGG["3-4. OD Demand Unit & Spatio-Temporal Clustering"]
    AGG --> MATCH{"5. Check Existing Native Routes vs. Detour Candidates"}
    MATCH -->|"Native Route Covers OD (e.g. Route 230)"| FEAS["6. Feasibility & Cost-Benefit Study"]
    MATCH -->|"Detour Needed (e.g. Route 78 via Park St)"| FEAS
    FEAS -->|"Infeasible / Negative Net Benefit"| ALT["Reject, Suggest Nearest Alternative, or Queue for Threshold"]
    FEAS -->|"Feasible (Pass Hard Constraints + Time-Occupancy Check)"| NOTIFY["7. Dual Notification: Contact Operator + Inform Passenger"]
    NOTIFY --> OP{"8-9. Operator Reviews Fleet Need & Time Slot"}
    OP -->|"Accepted (1 or N Buses / Multi-Route)"| ALLOT["8. Allot Bus(es) & Notify Passengers: Bus Allotted"]
    OP -->|"Rejected or SLA Timeout"| FALLBACK["Fallback to Secondary Route / Re-optimize"]
    ALLOT --> LEARN["10. Trip Execution, Feedback & Adaptive Learning Loop"]
    FALLBACK --> LEARN
    ALT --> LEARN
```

---

### Step-by-Step Specification

#### Step 1 — Live Passenger Request Submission
Passengers submit structured travel demand through the web/mobile interface:
- `origin_stop` (e.g., `Park Street`) and `destination_stop` (e.g., `Sealdah`, `Belghoria`, `Sodepur`)
- `passenger_count` ($n_r$, e.g., 1 individual or 20 office commuters raising a shared/grouped demand)
- `requested_time` & `service_period_type` (`Office_Peak` vs. `Normal_OffPeak`)
- `waiting_limit` ($W_r^{\max}$) and optional flexibility flags (willingness to split across buses/routes if group size exceeds single-bus spare capacity).

#### Step 2 — Request Ingestion into the Engine
The backend API (`POST /api/request`) validates inputs (valid stops, non-identical OD, realistic passenger count, anti-duplicate throttling), persists the record in `Live_Request_Table`, and passes valid requests into the Demand Engine.

#### Step 3 — Treating Every Source–Destination Request as a Demand Unit
Each request $r$ is modeled as a weighted demand tuple:
$$r = (p_r, d_r, n_r, a_r, t_{\text{req}}, \text{period}_r, W_r^{\max})$$
where each source–destination pair $(p_r, d_r)$ carries passenger volume $n_r$. When multiple users from the same pickup locality submit overlapping requests within a time window $\Delta t$, the **Demand Aggregation Layer** merges them into an **OD Cluster Matrix** at origin $p$:
$$\mathcal{C}_p = \{ (p \to d_k, \; N_{p,d_k}) \}_{k=1}^{K}$$

#### Step 4 — Illustrative Scenario: Park Street Office Cluster & Route 78
Consider 20 office commuters at **Park Street** requesting travel northwards/eastwards:
- Subgroup A: **6 passengers** $\rightarrow$ `Sealdah`
- Subgroup B: **7 passengers** $\rightarrow$ `Belghoria`
- Subgroup C: **7 passengers** $\rightarrow$ `Sodepur`

Notice how this interacts with our [Esplanade 50-route dataset](file:///c:/Users/utsab/OneDrive/Desktop/brt/data/esplanade_bus_routes_50.csv):
- **Route `78` (`RT_001`):** Regular sequence is `Esplanade → Chandni Chowk → M.G. Road → Girish Park → Shyambazar → Chiria More → Dunlop → Belghoria → Sodepur → Titagarh → Barrackpore Court`. It natively serves **Belghoria** and **Sodepur**, but does *not* touch **Park Street** or **Sealdah**.
- **Route `230` (`RT_030`):** Regular sequence is `Esplanade → Park Street → Moulali → Sealdah → Maniktala → Shyambazar → Dunlop → Belghoria → Agarpara Station`. It *already* covers **Park Street → Sealdah → Belghoria** with zero detour, though it stops at Agarpara before **Sodepur**.

#### Step 5 — Multi-Modal Route Study: Native Coverage vs. Detour Cost
For cluster $\mathcal{C}_{\text{Park Street}}$, the engine evaluates three candidate strategies simultaneously:
1. **Native Route Allocation (Zero Detour):** Check existing routes already passing `Park Street` and covering requested destinations (e.g., allocating or checking capacity on Route `230` for the 13 passengers bound for Sealdah + Belghoria).
2. **Single-Route Detour (e.g., Route `78`):** Evaluate detouring Route `78` (`Esplanade → Park Street → Moulali → Sealdah → Maniktala → Shyambazar → ... → Belghoria → Sodepur`), computing:
   - Additional distance $\Delta D_b$ and travel time $\Delta T_b$ (with congestion uncertainty $\kappa_e \sigma_e(t)$),
   - Operating cost impact ($\Delta D_b \times \text{cost/km}$ vs. expected fare revenue from 20 passengers),
   - Delay $\delta_j^c$ to existing onboard passengers,
   - Legal bus-road access $A_e^b$ and legal return path to `Shyambazar`.
3. **Hybrid Multi-Route Split:** Serve `Sealdah` + part of `Belghoria` via native Route `230` (or Sealdah connector) and route `Sodepur` + `Belghoria` via a Route `78` detour/relief bus—minimizing total detour penalty while serving 100% of the cluster.

#### Step 6 — Feasibility Study & Decision Verdict
The Feasibility Engine evaluates every candidate plan against hard operational rules before scoring system benefit:
- **Demand Significance (Stage I):** $DS_r \ge \theta$ (high cluster size $n=20$ strongly boosts $P_r$ and $C_r$).
- **Time-Dependent Spare Capacity (Stage II):**
  $$C_b - O_b(t_{\text{req}}) \ge n_{\text{assigned}}$$
  *(If $t_{\text{req}}$ is `Office_Peak` and $O_b(t) \approx 0.95\text{–}1.00 \, C_b$, regular in-service buses fail capacity feasibility—triggering a recommendation for a **relief/extra bus** rather than detouring a packed bus.)*
- **Detour & Delay Bounds:** $\Delta D_b \le L_b$, $\Delta T_b \le H_b$, lateral distance $\le M_b$, onboard delay $\delta_j^c \le \bar{\delta}_j$, and verified return path to $o_b$.
- **Verdict Output:** Produces a structured **Feasibility Report** (`FEASIBLE_DETOUR`, `FEASIBLE_NATIVE_MATCH`, `FEASIBLE_MULTI_BUS`, or `INFEASIBLE` with exact failure reason).

#### Step 7 — Dual Notification (Operator Proposal + Passenger Status)
Once a candidate passes feasibility, the system does **not** unilaterally force the bus off-route:
- **To Operator(s) (e.g., Route `78` Syndicate / Depot):** Sends a structured dispatch brief containing pickup hub (`Park Street`), destination breakdown (`Sealdah: 6, Belghoria: 7, Sodepur: 7`), requested time window, spare capacity check, estimated detour $\Delta D_b / \Delta T_b$, projected fare revenue vs. cost, and recommended fleet allocation (e.g., *"2 buses of Route 78"* or *"1 bus of Route 78 + 1 bus of Route 230"*).
- **To Passengers:** Sends an immediate transparent status notification:
  > *"The route is feasible to detour and Bus 78 has been contacted based on demand. Waiting for operator confirmation."*

#### Step 8 — Operator Acceptance & Final Allotment Confirmation
An interactive state machine governs confirmation:
- **If Operator Accepts:** Request state transitions from `Operator_Contacted` $\rightarrow$ `Allotted`. Passengers receive final confirmation:
  > *"Bus 78 has been allotted for your request from Park Street. Estimated arrival: [ETA], Bus Count/ID: [details]."*
- **If Operator Rejects or SLA Timer Expires:** The engine automatically activates the next highest-ranked feasible plan (e.g., Route `230` + transfer, or another corridor operator) or notifies passengers if no feasible service is available.

#### Step 9 — Time-of-Day Occupancy & Multi-Bus Fleet Sizing
To explicitly model your office-time vs. normal-time constraint:

| Time Regime | Typical Baseline Occupancy $O_b(t)/C_b$ | Spare Capacity ($C_b = 58$) | Recommended Operational Action |
|---|---|---|---|
| **Office Peak** (e.g., 08:30–11:00, 17:00–20:30) | **90% – 100%** | 0 – 5 seats | Regular buses cannot absorb 20 riders; dispatch **extra/relief bus(es)** if pre-booked, or split across multiple high-frequency routes. |
| **Shoulder Hours** (e.g., 11:00–12:30, 15:30–17:00) | **50% – 75%** | 14 – 29 seats | Feasible with **1–2 regular buses** (or 1 Route `78` + 1 Route `230`) within detour tolerances. |
| **Normal / Lean Off-Peak** (e.g., 12:30–15:30, late evening) | **2% – 30%** | 40 – 56 seats | Highly favorable for **single-bus detour**—turns near-empty trips into profitable high-occupancy runs. |

Based on total demand $N = \sum n_r$ and spare capacity $S_b(t) = C_b - O_b(t)$, the engine computes the required bus count:
$$k_b = \left\lceil \frac{N_{\text{assigned}}}{S_b(t)} \right\rceil$$
and notifies the relevant operator(s) so **the bus owners/operators make the final call** on releasing 1 bus, 2 buses on Route `78`, or coordinating 1 bus from Route `78` + 1 bus from another route (e.g., `230`).

#### Step 10 — Adaptive Learning from Live Feasibility & Operational Outcomes
Every completed or rejected cycle feeds into the **Adaptive Learning Module** (`Request_History_Table` + `User_Feedback_Table`):
1. **Occupancy Profile Learning:** Updates route-by-hour occupancy curves $\hat{O}_b(t)$ using real boarding/allotment logs rather than static assumptions.
2. **Operator Acceptance Modeling:** Learns acceptance probability $P(\text{accept} \mid b, t, \Delta D_b, \text{revenue})$ so the engine prioritizes routes whose operators historically approve viable off-peak detours.
3. **Travel-Time & Detour Calibration:** Adjusts edge uncertainty buffers $\sigma_e(t)$ based on actual vs. predicted detour durations along corridors like Park Street–Moulali–Sealdah.
4. **Demand Scoring Weight Tuning:** Periodically recalibrates $w_1\text{–}w_6$ in $DS_r$ based on which clusters consistently convert into successful, profitable trips.

---

## 3. Recommended Data & State Extensions

To implement Steps 1–10 cleanly on top of the existing project, add these state/schema extensions:

1. **Request Lifecycle State Machine (Extended from Section 6.7.3):**
   `Pending` $\rightarrow$ `Clustered_Scored` $\rightarrow$ `Feasible_Candidate_Found` $\rightarrow$ `Operator_Contacted` $\rightarrow$ `Allotted` (or `Operator_Declined_Reassigning`) $\rightarrow$ `In_Service` $\rightarrow$ `Completed` / `Unserved`
2. **Time-Slot Occupancy Table (`route_time_occupancy`):**
   Maps `(route_id, time_window_type)` $\rightarrow$ `(expected_occupancy_pct, spare_seats_est, detour_viability_flag)`.
3. **Operator Notification Endpoints:**
   - `POST /api/operator/propose` — Dispatch feasibility summary + bus count request to operator.
   - `POST /api/operator/respond` — Capture `accept` / `reject` / `counter_bus_count` and trigger passenger allotment alerts.

---

## 4. Phased Implementation Roadmap

1. **Phase 1 — Data & Time-Occupancy Foundation:** Combine [esplanade_bus_routes_50.csv](file:///c:/Users/utsab/OneDrive/Desktop/brt/data/esplanade_bus_routes_50.csv) with a normalized stop table (`stops.csv`) and time-of-day occupancy profiles (`Office_Peak` vs. `Normal_OffPeak`).
2. **Phase 2 — Demand Clustering & Native-vs-Detour Engine:** Implement OD cluster aggregation (like the 20-passenger Park Street scenario) and a dual evaluator comparing native routes (`230`) against detourable routes (`78`) + fleet count $k_b$.
3. **Phase 3 — Operator-in-the-Loop Handshake & Alerts:** Build the REST API and dual notification workflow (`"Route feasible, Bus 78 contacted"` $\rightarrow$ `"Bus 78 allotted"`).
4. **Phase 4 — Adaptive Learning Loop:** Log operator responses, realized travel times, and load factors to continuously refine feasibility thresholds and scoring weights.
