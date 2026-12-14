"""
Verification suite for:
1. RollingHorizonManager (moving time window, live re-aggregation, expiration)
2. TransitDatabase (13-table SQLite schema & CSV seeding)
3. FastAPI REST Backend (all 7 endpoints via TestClient)
4. Adaptive Retraining Pipeline (`retrain_pipeline.py`)
"""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import sys

from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app import create_app
from engine.pipeline import TransitDecisionPipeline
from engine.rolling_horizon import RollingHorizonManager
from engine.storage import TransitDatabase
from ml_pipeline.retrain_pipeline import run_adaptive_retrain


def test_rolling_horizon_reoptimization_and_expiration() -> None:
    pipe = TransitDecisionPipeline(BASE_DIR)
    rh = RollingHorizonManager(pipe, horizon_minutes=30)

    # Wave 1 at 14:00: 10 pax Esplanade -> Sodepur (14:20)
    res1 = rh.submit_and_reoptimize(
        [
            {
                "request_id": "RH_W1_1",
                "source_stop": "Esplanade",
                "destination_stop": "Sodepur",
                "number_of_passengers": 10,
                "preferred_detour_time": "14:20",
                "request_time": "2026-10-06 14:00",
            }
        ],
        current_time_hhmm="14:00",
    )
    assert len(res1["active_bundles"]) == 1
    assert res1["active_bundles"][0].cluster.total_passengers == 10

    # Wave 2 at 14:06: 12 more pax Esplanade -> Sealdah & Belgharia (14:20)
    res2 = rh.submit_and_reoptimize(
        [
            {
                "request_id": "RH_W2_1",
                "source_stop": "Esplanade",
                "destination_stop": "Sealdah",
                "number_of_passengers": 6,
                "preferred_detour_time": "14:20",
                "request_time": "2026-10-06 14:06",
            },
            {
                "request_id": "RH_W2_2",
                "source_stop": "Esplanade",
                "destination_stop": "Belgharia",
                "number_of_passengers": 6,
                "preferred_detour_time": "14:20",
                "request_time": "2026-10-06 14:06",
            },
        ],
        current_time_hhmm="14:06",
    )
    assert len(res2["active_bundles"]) == 1
    b2 = res2["active_bundles"][0]
    assert b2.cluster.total_passengers == 22
    assert any(o.option_type == "Split-Route" for o in b2.recommended_options)

    # Advance clock to 14:35 -> 14:20 requests expire cleanly
    res3 = rh.submit_and_reoptimize([], current_time_hhmm="14:35")
    assert res3["expired_count"] == 3
    assert len(res3["active_bundles"]) == 0


def test_sqlite_13_tables_and_fastapi_end_to_end(tmp_path: Path) -> None:
    db_file = tmp_path / "test_transit.db"
    app = create_app(BASE_DIR, db_path=db_file, retrain_threshold=1)
    client = TestClient(app)

    # 1. Health & 13-table seed counts
    r_health = client.get("/api/v1/health")
    assert r_health.status_code == 200
    h_data = r_health.json()
    assert h_data["esplanade_routes"] == 246
    counts = h_data["db_tables"]
    assert len(counts) == 13
    assert counts["route_master"] == 618
    assert counts["requests"] == 1013
    assert counts["demand_clusters"] == 450

    # 2. Alias stop search
    r_search = client.get("/api/v1/stops/search", params={"q": "B.B.D"})
    assert r_search.status_code == 200
    assert any(x["stop_id"] == "bus_dalhousie" for x in r_search.json()["results"])

    # 3. Invalid request returns 400
    r_bad = client.post(
        "/api/v1/requests",
        json={
            "request_id": "API_BAD_1",
            "source_stop": "Invalid Hub Z",
            "destination_stop": "Esplanade",
            "number_of_passengers": 3,
            "preferred_detour_time": "14:15",
        },
    )
    assert r_bad.status_code == 400

    # 4. Submit multi-destination live requests (Normal Time 14:15 at Esplanade)
    r_ok1 = client.post(
        "/api/v1/requests",
        json={
            "request_id": "API_OK_1",
            "source_stop": "Esplanade",
            "destination_stop": "Sodepur",
            "number_of_passengers": 8,
            "preferred_detour_time": "14:15",
            "request_time": "2026-10-06 14:00",
        },
    )
    assert r_ok1.status_code == 200
    r_ok2 = client.post(
        "/api/v1/requests",
        json={
            "request_id": "API_OK_2",
            "source_stop": "Esplanade",
            "destination_stop": "Sealdah",
            "number_of_passengers": 6,
            "preferred_detour_time": "14:15",
            "request_time": "2026-10-06 14:01",
        },
    )
    assert r_ok2.status_code == 200

    # Verify Stage-1 notification is already persisted BEFORE operator decision
    r_pre = client.get("/api/v1/requests/API_OK_1")
    assert r_pre.status_code == 200
    pre_stages = [n["stage"] for n in r_pre.json()["notifications"]]
    assert "STAGE_1_FEASIBLE_CONTACT" in pre_stages

    # Capture historical_demand count/freq in SQLite before operator decision
    with sqlite3.connect(db_file) as conn:
        hist_before = conn.execute("SELECT COALESCE(SUM(request_frequency), 0) FROM historical_demand").fetchone()[0]

    # 5. Operator checks pending recommendations & approves top option (triggers auto-retrain since threshold=1)
    r_recs = client.get("/api/v1/operator/recommendations")
    assert r_recs.status_code == 200
    recs = r_recs.json()["recommendations"]
    assert len(recs) == 1
    cid = recs[0]["cluster_id"]
    assert recs[0]["total_passengers"] == 14

    r_dec = client.post(
        "/api/v1/operator/decisions",
        json={
            "cluster_id": cid,
            "action": "Modified & Approved",
            "option_index": 0,
            "operator_reason": "Approved via API test",
        },
    )
    assert r_dec.status_code == 200
    dec_payload = r_dec.json()
    dec = dec_payload["decision"]
    assert dec["buses_allocated"] >= 1
    assert "allotted" in dec["stage_2_passenger_message"].lower()

    # Verify automatic SQLite-backed adaptive retrain fired
    assert dec_payload["adaptive_retrain"]["retrained"] is True
    assert dec_payload["adaptive_retrain"]["entry"]["promoted"] is True
    prep_sum = json.loads((BASE_DIR / "artifacts" / "v1" / "preprocessed_summary.json").read_text(encoding="utf-8"))
    assert prep_sum["data_source_mode"] == f"sqlite:{db_file.name}"

    # Verify SQLite historical_demand updated persistently
    with sqlite3.connect(db_file) as conn:
        hist_after = conn.execute("SELECT COALESCE(SUM(request_frequency), 0) FROM historical_demand").fetchone()[0]
    assert hist_after > hist_before

    # 6. Check request status now links to operator decision + BOTH Stage-1 and Stage-2 notifications
    r_status = client.get("/api/v1/requests/API_OK_1")
    assert r_status.status_code == 200
    assert r_status.json()["operator_decision"]["decision_id"] == dec["decision_id"]
    post_stages = [n["stage"] for n in r_status.json()["notifications"]]
    assert "STAGE_1_FEASIBLE_CONTACT" in post_stages
    assert "STAGE_2_ALLOTTED" in post_stages

    # 7. Corridor analytics endpoint
    r_ana = client.get("/api/v1/analytics/corridors")
    assert r_ana.status_code == 200
    assert r_ana.json()["total_requests"] >= 1015


def test_adaptive_retrain_threshold_and_promotion() -> None:
    skip_res = run_adaptive_retrain(new_decisions_count=10, min_decisions_threshold=50, force=False)
    assert skip_res["retrained"] is False

    retrain_res = run_adaptive_retrain(new_decisions_count=50, force=True)
    assert retrain_res["retrained"] is True
    assert retrain_res["entry"]["promoted"] is True
    assert (BASE_DIR / "artifacts" / "retrain_history.json").exists()


def test_operator_sla_escalation_api(tmp_path: Path) -> None:
    db_file = tmp_path / "sla_test.db"
    app = create_app(BASE_DIR, db_path=db_file, retrain_threshold=50)
    client = TestClient(app)

    r_sub = client.post(
        "/api/v1/requests",
        json={
            "request_id": "SLA_REQ_1",
            "source_stop": "Esplanade",
            "destination_stop": "Sodepur",
            "number_of_passengers": 8,
            "preferred_detour_time": "14:20",
            "request_time": "2026-10-06 14:00",
        },
    )
    assert r_sub.status_code == 200
    r_sub2 = client.post(
        "/api/v1/requests",
        json={
            "request_id": "SLA_REQ_2",
            "source_stop": "Esplanade",
            "destination_stop": "Sealdah",
            "number_of_passengers": 6,
            "preferred_detour_time": "14:20",
            "request_time": "2026-10-06 14:01",
        },
    )
    assert r_sub2.status_code == 200

    # At 14:27 (7 min after last contact at 14:20) trigger SLA check (5 min threshold)
    r_sla = client.post(
        "/api/v1/operator/check-sla",
        json={"current_time_hhmm": "14:27", "sla_minutes": 5},
    )
    assert r_sla.status_code == 200
    sla_data = r_sla.json()
    assert sla_data["escalated_count"] == 1
    assert sla_data["escalations"][0]["escalated_to_index"] == 1

    r_recs = client.get("/api/v1/operator/recommendations")
    rec = r_recs.json()["recommendations"][0]
    assert rec["active_option_index"] == 1
    assert rec["sla_escalations"] == 1
    assert "Fallback Option #2" in rec["stage_1_notifications"]["passenger_message"]
