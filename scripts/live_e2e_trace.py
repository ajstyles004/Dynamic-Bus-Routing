"""
Live End-to-End Flow Trace & Model Performance Inspection Script.

Exercises the complete FastAPI + RollingHorizon + ML + Feasibility + OSRM Detour +
SQLite Persistence + Stage-1/Stage-2 Notification + Adaptive Learning flow across
multiple live user demand waves.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
import sys

from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app import create_app


def banner(title: str) -> None:
    print("\n" + "=" * 88)
    print(title)
    print("=" * 88)


def main() -> None:
    trace_db = BASE_DIR / "data" / "live_trace_test.db"
    if trace_db.exists():
        trace_db.unlink()

    t_boot = time.perf_counter()
    app = create_app(BASE_DIR, db_path=trace_db, retrain_threshold=50)
    client = TestClient(app)
    print(f"System initialized in {(time.perf_counter() - t_boot):.2f}s | DB: {trace_db.name}")

    health = client.get("/api/v1/health").json()
    print(f"Routes loaded: {health['routes_loaded']} | Esplanade-connected routes: {health['esplanade_routes']}")

    # ------------------------------------------------------------------
    # WAVE 1: 14:00 Normal Time - 12 Pax at Esplanade + 1 Invalid Request
    # ------------------------------------------------------------------
    banner("WAVE 1 (14:00 Normal Time): 12 Pax at Esplanade -> Sodepur (8) & Belgharia (4) + 1 Invalid Stop")

    r_bad = client.post(
        "/api/v1/requests",
        json={
            "request_id": "LIVE_BAD_01",
            "source_stop": "Unknown Stop 404",
            "destination_stop": "Esplanade",
            "number_of_passengers": 2,
            "preferred_detour_time": "14:25",
        },
    )
    print(f"[Validation Rejection] HTTP {r_bad.status_code} -> {r_bad.json()['detail']}")

    for req_body in [
        {
            "request_id": "LIVE_W1_01",
            "source_stop": "Esplanade",
            "destination_stop": "Sodepur",
            "number_of_passengers": 8,
            "preferred_detour_time": "14:25",
            "request_time": "2026-10-06 14:00",
        },
        {
            "request_id": "LIVE_W1_02",
            "source_stop": "Esplanade",
            "destination_stop": "Belgharia",
            "number_of_passengers": 4,
            "preferred_detour_time": "14:25",
            "request_time": "2026-10-06 14:01",
        },
    ]:
        t0 = time.perf_counter()
        resp = client.post("/api/v1/requests", json=req_body)
        ms = (time.perf_counter() - t0) * 1000
        data = resp.json()
        print(
            f"[Accepted] {req_body['request_id']} ({req_body['source_stop']} -> {req_body['destination_stop']}, "
            f"{req_body['number_of_passengers']} pax) in {ms:.1f} ms | "
            f"Window={data['request']['time_window']} ({data['request']['requested_time_period']})"
        )

    recs_w1 = client.get("/api/v1/operator/recommendations").json()["recommendations"]
    c1 = recs_w1[0]
    print(
        f"\n[Wave 1 Cluster {c1['cluster_id']}] {c1['source_area']} -> [{c1['destination_breakdown']}] | "
        f"Pax={c1['total_passengers']} | DemandScore={c1['demand_score']} ({c1['priority_label']})"
    )
    print(f"  Top Option: [{c1['options'][0]['option_type']}] {c1['options'][0]['allocation_summary']} "
          f"(Detour +{c1['options'][0]['combined_detour_distance_km']} km, Cost={c1['options'][0]['combined_detour_cost']})")
    print(f"  Stage-1 Alert: {c1['stage_1_notifications']['passenger_message']}")

    # ------------------------------------------------------------------
    # WAVE 2: 14:07 Rolling Horizon Update - 8 More Commuters at Esplanade -> Sealdah
    # ------------------------------------------------------------------
    banner("WAVE 2 (14:07 Rolling Horizon): +8 Pax at Esplanade -> Sealdah join before operator call (Total = 20 Pax)")

    t0 = time.perf_counter()
    r_w2 = client.post(
        "/api/v1/requests",
        json={
            "request_id": "LIVE_W2_01",
            "source_stop": "Esplanade",
            "destination_stop": "Sealdah",
            "number_of_passengers": 8,
            "preferred_detour_time": "14:25",
            "request_time": "2026-10-06 14:07",
        },
    )
    ms_w2 = (time.perf_counter() - t0) * 1000
    print(f"[Accepted Wave 2] LIVE_W2_01 (Esplanade -> Sealdah, 8 pax) re-evaluated rolling horizon in {ms_w2:.1f} ms")

    recs_w2 = client.get("/api/v1/operator/recommendations").json()["recommendations"]
    c2 = recs_w2[0]
    print(
        f"\n[Updated Cluster {c2['cluster_id']}] {c2['source_area']} -> [{c2['destination_breakdown']}] | "
        f"Pax={c2['total_passengers']} | DemandScore={c2['demand_score']} ({c2['priority_label']})"
    )

    # Inspect candidate-level feasibility, occupancy, and ML vs formula detour scores
    bundle2 = app.state.horizon.active_recommendations[c2["cluster_id"]]
    feas_cnt = sum(1 for x in bundle2.candidates if x.feasible_or_not == "Feasible")
    print(f"  Evaluated {len(bundle2.candidates)} Esplanade routes -> {feas_cnt} Feasible for full cluster:")
    for cand in bundle2.candidates[:5]:
        print(
            f"    - Route {cand.route_name:7s} (dir {cand.direction}) | {cand.feasible_or_not:12s} | "
            f"Occ={cand.expected_occupancy_percent:2d}% ({cand.available_seats_estimate} free) | "
            f"FeasScore={cand.feasibility_score:.3f} (ML={cand.ml_feasibility_prob:.3f}) | "
            f"Detour=+{cand.detour.extra_distance_km}km/{cand.detour.extra_time_min}m | "
            f"Cost={cand.detour.detour_cost_score:.3f} (ML={cand.detour.ml_detour_cost_score:.3f}, {cand.detour.impact_level})"
        )

    print("\n  Ranked Allocation Options (Split-Route vs Single-Route):")
    for idx, opt in enumerate(c2["options"], 1):
        print(
            f"    {idx}. [{opt['option_type']:12s}] {opt['allocation_summary']} | "
            f"Detour=+{opt['combined_detour_distance_km']}km | Cost={opt['combined_detour_cost']:.3f} | "
            f"ML_ApprovalProb={opt['ml_approval_prob']:.3f} | RankScore={opt['rank_score']:.4f}\n"
            f"       Assignment: {opt['destination_assignment']}"
        )

    # Check pre-decision Stage-1 notification persisted in DB
    pre_status = client.get("/api/v1/requests/LIVE_W1_01").json()
    print(f"\n[Pre-Decision DB Notifications for LIVE_W1_01]: {[ (n['stage'], n['message']) for n in pre_status['notifications'] ]}")

    # Capture historical_demand before decision
    with sqlite3.connect(trace_db) as conn:
        his_before = conn.execute(
            "SELECT destination_stop, request_frequency, prior_acceptance_rate FROM historical_demand "
            "WHERE source_stop_id='bus_esplanade' AND destination_stop_id IN ('bus_sodepur','bus_sealdah','bus_belgharia') "
            "AND day_of_week='Tuesday' AND time_of_day='11:00-16:30'"
        ).fetchall()
    print(f"[Historical Demand BEFORE Operator Call]: {his_before}")

    # Operator approves Option 1 (Top Split-Route)
    dec_resp = client.post(
        "/api/v1/operator/decisions",
        json={
            "cluster_id": c2["cluster_id"],
            "action": "Modified & Approved",
            "option_index": 0,
            "operator_reason": "Normal-time occupancy is 1-2%; split-route eliminates detour distance to +0.0 km.",
        },
    ).json()
    dec = dec_resp["decision"]
    print(f"\n[Operator Decision]: {dec['action']} -> {dec['allocation_summary']} ({dec['buses_allocated']} buses)")
    print(f"[Stage-2 Notification]: {dec['stage_2_passenger_message']}")

    post_status = client.get("/api/v1/requests/LIVE_W1_01").json()
    print(f"[Post-Decision DB Notifications for LIVE_W1_01]: {[ (n['stage'], n['message']) for n in post_status['notifications'] ]}")

    with sqlite3.connect(trace_db) as conn:
        his_after = conn.execute(
            "SELECT destination_stop, request_frequency, prior_acceptance_rate FROM historical_demand "
            "WHERE source_stop_id='bus_esplanade' AND destination_stop_id IN ('bus_sodepur','bus_sealdah','bus_belgharia') "
            "AND day_of_week='Tuesday' AND time_of_day='11:00-16:30'"
        ).fetchall()
    print(f"[Historical Demand AFTER Operator Call (SQLite EMA updated)]: {his_after}")

    # ------------------------------------------------------------------
    # WAVE 3: 18:05 Office Peak - Same 20-Pax Demand Under ~95% Occupancy
    # ------------------------------------------------------------------
    banner("WAVE 3 (18:05 Office Time): Same 20-Pax Esplanade Demand at 18:20 -> Peak Occupancy Rejection")

    for rid, dst, pax in [("LIVE_W3_01", "Sodepur", 8), ("LIVE_W3_02", "Belgharia", 4), ("LIVE_W3_03", "Sealdah", 8)]:
        client.post(
            "/api/v1/requests",
            json={
                "request_id": rid,
                "source_stop": "Esplanade",
                "destination_stop": dst,
                "number_of_passengers": pax,
                "preferred_detour_time": "18:20",
                "day_of_week": "Wednesday",
                "request_time": "2026-10-07 18:05",
            },
        )
    c3 = client.get("/api/v1/operator/recommendations").json()["recommendations"][0]
    b3 = app.state.horizon.active_recommendations[c3["cluster_id"]]
    feas_w3 = sum(1 for x in b3.candidates if x.feasible_or_not == "Feasible")
    print(f"[Office Peak Cluster {c3['cluster_id']}] DemandScore={c3['demand_score']} ({c3['priority_label']}) | Feasible={feas_w3}/{len(b3.candidates)}")
    for cand in b3.candidates[:3]:
        print(
            f"    - Route {cand.route_name:7s} | {cand.feasible_or_not:12s} | Occ={cand.expected_occupancy_percent}% "
            f"({cand.available_seats_estimate} free for 20 pax) | ML_FeasProb={cand.ml_feasibility_prob:.3f} | "
            f"Reason: {cand.rejection_reason}"
        )
    dec3 = client.post(
        "/api/v1/operator/decisions",
        json={"cluster_id": c3["cluster_id"], "action": "Rejected", "option_index": 0, "operator_reason": "Office peak ~95% full"},
    ).json()["decision"]
    print(f"[Operator Decision]: {dec3['action']} -> {dec3['stage_2_passenger_message']}")

    # ------------------------------------------------------------------
    # WAVE 4: 15:00 Normal Time - Divergent South + North-East Corridor (Garia & Airport)
    # ------------------------------------------------------------------
    banner("WAVE 4 (15:00 Normal Time): Generalized Non-78 Corridors -> Garia (10) & Airport 1no (8)")

    for rid, dst, pax in [("LIVE_W4_01", "Garia", 10), ("LIVE_W4_02", "Airport 1no", 8)]:
        client.post(
            "/api/v1/requests",
            json={
                "request_id": rid,
                "source_stop": "Esplanade",
                "destination_stop": dst,
                "number_of_passengers": pax,
                "preferred_detour_time": "15:20",
                "day_of_week": "Thursday",
                "request_time": "2026-10-08 15:00",
            },
        )
    c4 = client.get("/api/v1/operator/recommendations").json()["recommendations"][0]
    print(f"[Cluster {c4['cluster_id']}] {c4['source_area']} -> [{c4['destination_breakdown']}] | DemandScore={c4['demand_score']}")
    for idx, opt in enumerate(c4["options"][:3], 1):
        print(
            f"    {idx}. [{opt['option_type']:12s}] {opt['allocation_summary']} | "
            f"Detour=+{opt['combined_detour_distance_km']}km | Cost={opt['combined_detour_cost']:.3f} | "
            f"{opt['destination_assignment']}"
        )
    dec4 = client.post(
        "/api/v1/operator/decisions",
        json={"cluster_id": c4["cluster_id"], "action": "Modified & Approved", "option_index": 0, "operator_reason": "Split across South & Airport Esplanade routes"},
    ).json()["decision"]
    print(f"[Stage-2 Notification]: {dec4['stage_2_passenger_message']}")

    analytics = client.get("/api/v1/analytics/corridors").json()
    banner("FINAL ANALYTICS SNAPSHOT")
    print(f"Total requests in DB: {analytics['total_requests']} | Esplanade-linked: {analytics['esplanade_requests']}")
    print(f"Operator decisions distribution: {analytics['operator_decision_counts']}")


if __name__ == "__main__":
    main()
