"""
Verification & Live Scenario Runner for 3 Distinct Passenger Demand Scenarios:
1. Scenario A (Normal Off-Peak · Single/IT-Corridor Concentrated Demand):
   Esplanade -> Bantala IT Park (14 pax) + Sector V (8 pax) at 14:20
2. Scenario B (Divergent Multi-Corridor Demand + Rolling Horizon + SLA Fallback):
   Esplanade -> Jadavpur 8B (10 pax) joined by Howrah Station (12 pax) at 15:15
3. Scenario C (Office Peak High-Occupancy Demand + Peak Protection + Relief Bus):
   Esplanade -> Barasat (12 pax) + Airport 1no (10 pax) at 18:15
"""

from __future__ import annotations

from pathlib import Path
import sys

from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app import create_app


def _build_client(tmp_path: Path, name: str) -> TestClient:
    app = create_app(BASE_DIR, db_path=tmp_path / f"{name}.db", retrain_threshold=50)
    return TestClient(app)


def test_scenario_1_concentrated_it_corridor_normal_hours(tmp_path: Path) -> None:
    """Type 1: 22-pax Normal-Time East IT Corridor demand (uses newly integrated AC-15 / IT routes)."""
    client = _build_client(tmp_path, "scen1")

    r1 = client.post(
        "/api/v1/requests",
        json={
            "request_id": "SC1_R1",
            "source_stop": "Esplanade",
            "destination_stop": "Bantala IT Park",
            "number_of_passengers": 14,
            "preferred_detour_time": "14:20",
            "day_of_week": "Tuesday",
            "request_time": "2026-10-06 14:00",
        },
    )
    assert r1.status_code == 200
    r2 = client.post(
        "/api/v1/requests",
        json={
            "request_id": "SC1_R2",
            "source_stop": "Esplanade",
            "destination_stop": "Sector V",
            "number_of_passengers": 8,
            "preferred_detour_time": "14:20",
            "day_of_week": "Tuesday",
            "request_time": "2026-10-06 14:02",
        },
    )
    assert r2.status_code == 200

    recs = client.get("/api/v1/operator/recommendations").json()["recommendations"]
    assert len(recs) == 1
    c = recs[0]
    assert c["total_passengers"] == 22
    assert c["requested_time_period"] == "Normal Time"
    assert c["options"][0]["option_type"] in ("Single-Route", "Split-Route")
    assert c["options"][0]["total_buses"] >= 1

    dec = client.post(
        "/api/v1/operator/decisions",
        json={
            "cluster_id": c["cluster_id"],
            "action": "Approved",
            "option_index": 0,
            "operator_reason": "Normal-hour IT corridor demand well within capacity.",
        },
    ).json()["decision"]
    assert "allotted" in dec["stage_2_passenger_message"].lower()


def test_scenario_2_divergent_corridors_split_and_sla_fallback(tmp_path: Path) -> None:
    """Type 2: Divergent South + West demand merging dynamically & triggering SLA escalation."""
    client = _build_client(tmp_path, "scen2")

    # Wave 1 at 14:55
    r1 = client.post(
        "/api/v1/requests",
        json={
            "request_id": "SC2_R1",
            "source_stop": "Esplanade",
            "destination_stop": "Jadavpur 8B",
            "number_of_passengers": 10,
            "preferred_detour_time": "15:15",
            "day_of_week": "Thursday",
            "request_time": "2026-10-08 14:55",
        },
    )
    assert r1.status_code == 200

    # Wave 2 at 15:01 joins before operator decision
    r2 = client.post(
        "/api/v1/requests",
        json={
            "request_id": "SC2_R2",
            "source_stop": "Esplanade",
            "destination_stop": "Howrah Station",
            "number_of_passengers": 12,
            "preferred_detour_time": "15:15",
            "day_of_week": "Thursday",
            "request_time": "2026-10-08 15:01",
        },
    )
    assert r2.status_code == 200

    recs = client.get("/api/v1/operator/recommendations").json()["recommendations"]
    assert len(recs) == 1
    c = recs[0]
    assert c["total_passengers"] == 22
    assert any(o["option_type"] == "Split-Route" for o in c["options"])

    # Simulate primary operator missing 5-minute SLA -> auto-escalates to Option #2
    sla = client.post(
        "/api/v1/operator/check-sla",
        json={"current_time_hhmm": "15:21", "sla_minutes": 5},
    ).json()
    assert sla["escalated_count"] == 1
    assert sla["escalations"][0]["escalated_to_index"] == 1

    # Fallback operator approves Option #2 (index 1)
    dec = client.post(
        "/api/v1/operator/decisions",
        json={
            "cluster_id": c["cluster_id"],
            "action": "Modified & Approved",
            "option_index": 1,
            "operator_reason": "Accepted SLA fallback split across South & West corridors.",
        },
    ).json()["decision"]
    assert dec["buses_allocated"] >= 2


def test_scenario_3_office_peak_protection_and_relief_bus(tmp_path: Path) -> None:
    """Type 3: Office-Peak ~95% occupancy blocks regular detours & suggests Relief-Bus."""
    client = _build_client(tmp_path, "scen3")

    for rid, dst, pax in [("SC3_R1", "Barasat", 12), ("SC3_R2", "Airport 1no", 10)]:
        resp = client.post(
            "/api/v1/requests",
            json={
                "request_id": rid,
                "source_stop": "Esplanade",
                "destination_stop": dst,
                "number_of_passengers": pax,
                "preferred_detour_time": "18:15",
                "day_of_week": "Wednesday",
                "request_time": "2026-10-07 18:00",
            },
        )
        assert resp.status_code == 200

    recs = client.get("/api/v1/operator/recommendations").json()["recommendations"]
    assert len(recs) == 1
    c = recs[0]
    assert c["total_passengers"] == 22
    assert c["requested_time_period"] == "Office Time"
    assert c["options"][0]["option_type"] == "Unfeasible"
    assert c["options"][0]["relief_bus_recommended"] is True
    assert len(c["options"]) >= 2
    assert c["options"][1]["option_type"] == "Relief-Bus"

    # Operator approves spare depot Relief-Bus (Option #2) during peak rush
    dec = client.post(
        "/api/v1/operator/decisions",
        json={
            "cluster_id": c["cluster_id"],
            "action": "Modified & Approved",
            "option_index": 1,
            "operator_reason": "Regular buses ~95% full; dispatched depot relief bus.",
        },
    ).json()["decision"]
    assert dec["buses_allocated"] >= 1
    assert "allotted" in dec["stage_2_passenger_message"].lower()
