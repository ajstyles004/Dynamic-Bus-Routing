"""
Performance & Stress Evaluation Suite across Best, Average, and Worst Cases:

1. BEST CASE:
   Low normal-time occupancy (1-2%), shared corridor destinations, +0.0 km detour,
   Rs. 0.0 extra cost, single bus immediate Option #1 operator approval.

2. AVERAGE CASE:
   Multi-wave rolling arrival across branching stops with tolerable non-zero detour
   (> 0 km, <= route limit), INR cost tradeoff, plus Operator 5-min SLA escalation
   and Modified & Approved fallback dispatch.

3. WORST CASE:
   (A) Invalid stops, out-of-range passenger counts (0 / 99), and duplicate spam
       rejected cleanly with HTTP 400 before touching optimization.
   (B) High-volume (35 pax) Office Peak (~95% full) demand across opposing ends
       (Budge Budge SW + Barrackpore Court N) -> regular buses strictly protected
       (Unfeasible for regular detour, Relief-Bus flagged, operator rejects diversion).
"""

from __future__ import annotations

from pathlib import Path
import sys

from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app import create_app


def _client(tmp_path: Path, tag: str) -> TestClient:
    app = create_app(BASE_DIR, db_path=tmp_path / f"{tag}.db", retrain_threshold=50)
    return TestClient(app)


def test_best_case_zero_detour_single_route_immediate_approval(tmp_path: Path) -> None:
    """BEST CASE: Shared corridor in low-occupancy Normal Time -> +0.0 km detour, 1 bus approved."""
    client = _client(tmp_path, "best_case")

    for rid, dst, pax in [("BEST_1", "Jadavpur 8B", 8), ("BEST_2", "Gariahat", 6)]:
        resp = client.post(
            "/api/v1/requests",
            json={
                "request_id": rid,
                "source_stop": "Esplanade",
                "destination_stop": dst,
                "number_of_passengers": pax,
                "preferred_detour_time": "14:15",
                "day_of_week": "Tuesday",
                "request_time": "2026-10-06 14:00",
            },
        )
        assert resp.status_code == 200

    rec = client.get("/api/v1/operator/recommendations").json()["recommendations"][0]
    assert rec["total_passengers"] == 14
    assert rec["requested_time_period"] == "Normal Time"

    top = rec["options"][0]
    assert top["option_type"] == "Single-Route"
    assert top["combined_detour_distance_km"] == 0.0
    assert top["estimated_extra_cost_inr"] == 0.0
    assert top["total_buses"] == 1

    dec = client.post(
        "/api/v1/operator/decisions",
        json={
            "cluster_id": rec["cluster_id"],
            "action": "Approved",
            "option_index": 0,
            "operator_reason": "Best case: zero detour, low crowd, 1 bus suffices.",
        },
    ).json()["decision"]
    assert dec["action"] == "Approved"
    assert dec["buses_allocated"] == 1
    assert "allotted" in dec["stage_2_passenger_message"].lower()


def test_average_case_moderate_detour_split_and_sla_fallback(tmp_path: Path) -> None:
    """AVERAGE CASE: Rolling horizon merge with small tolerable detour (>0 km) + SLA fallback."""
    client = _client(tmp_path, "avg_case")

    # Wave 1
    r1 = client.post(
        "/api/v1/requests",
        json={
            "request_id": "AVG_1",
            "source_stop": "Esplanade",
            "destination_stop": "Bantala IT Park",
            "number_of_passengers": 14,
            "preferred_detour_time": "15:15",
            "day_of_week": "Wednesday",
            "request_time": "2026-10-07 14:55",
        },
    )
    assert r1.status_code == 200

    # Wave 2 joins 6 minutes later
    r2 = client.post(
        "/api/v1/requests",
        json={
            "request_id": "AVG_2",
            "source_stop": "Esplanade",
            "destination_stop": "Sector V",
            "number_of_passengers": 8,
            "preferred_detour_time": "15:15",
            "day_of_week": "Wednesday",
            "request_time": "2026-10-07 15:01",
        },
    )
    assert r2.status_code == 200

    rec = client.get("/api/v1/operator/recommendations").json()["recommendations"][0]
    assert rec["total_passengers"] == 22
    top = rec["options"][0]
    assert 0.0 < top["combined_detour_distance_km"] <= 3.5
    assert top["estimated_extra_cost_inr"] > 0.0

    # Simulate primary operator SLA timeout at 15:21 -> escalates to Option #2
    sla = client.post(
        "/api/v1/operator/check-sla",
        json={"current_time_hhmm": "15:21", "sla_minutes": 5},
    ).json()
    assert sla["escalated_count"] == 1

    dec = client.post(
        "/api/v1/operator/decisions",
        json={
            "cluster_id": rec["cluster_id"],
            "action": "Modified & Approved",
            "option_index": 1,
            "operator_reason": "Average case: minor tolerable detour approved via SLA fallback.",
        },
    ).json()["decision"]
    assert dec["action"] == "Modified & Approved"
    assert dec["buses_allocated"] >= 2


def test_worst_case_dirty_inputs_and_peak_cross_city_overload(tmp_path: Path) -> None:
    """WORST CASE: Invalid/spam requests blocked + 35-pax opposing corridors at ~95% Office Peak."""
    client = _client(tmp_path, "worst_case")

    # 3A: Bad / invalid / duplicate requests must fail cleanly at entry
    bad_payloads = [
        {"request_id": "W_BAD_STOP", "source_stop": "Unknown Ghost Stop 404", "destination_stop": "Esplanade", "number_of_passengers": 5, "preferred_detour_time": "18:15"},
        {"request_id": "W_BAD_ZERO", "source_stop": "Esplanade", "destination_stop": "Garia", "number_of_passengers": 0, "preferred_detour_time": "18:15"},
        {"request_id": "W_BAD_OVER", "source_stop": "Esplanade", "destination_stop": "Garia", "number_of_passengers": 99, "preferred_detour_time": "18:15"},
    ]
    for bp in bad_payloads:
        assert client.post("/api/v1/requests", json=bp).status_code == 400

    # 3B: High-volume (35 pax) Office Peak opposing corridors: South-West (Budge Budge) + North (Barrackpore Court)
    for rid, dst, pax, rtime in [
        ("W_PK_1", "Budge Budge", 18, "2026-10-08 18:00"),
        ("W_PK_2", "Barrackpore Court", 17, "2026-10-08 18:01"),
    ]:
        ok = client.post(
            "/api/v1/requests",
            json={
                "request_id": rid,
                "source_stop": "Esplanade",
                "destination_stop": dst,
                "number_of_passengers": pax,
                "preferred_detour_time": "18:15",
                "day_of_week": "Thursday",
                "request_time": rtime,
            },
        )
        assert ok.status_code == 200

    # Duplicate click 1 minute later must also be rejected (HTTP 400)
    dup = client.post(
        "/api/v1/requests",
        json={
            "request_id": "W_PK_DUP",
            "source_stop": "Esplanade",
            "destination_stop": "Budge Budge",
            "number_of_passengers": 18,
            "preferred_detour_time": "18:15",
            "day_of_week": "Thursday",
            "request_time": "2026-10-08 18:02",
        },
    )
    assert dup.status_code == 400

    rec = client.get("/api/v1/operator/recommendations").json()["recommendations"][0]
    assert rec["total_passengers"] == 35
    assert rec["requested_time_period"] == "Office Time"
    assert rec["options"][0]["option_type"] == "Unfeasible"
    assert rec["options"][0]["total_buses"] == 0

    # Operator formally rejects regular-bus detour to protect packed peak commuters
    dec = client.post(
        "/api/v1/operator/decisions",
        json={
            "cluster_id": rec["cluster_id"],
            "action": "Rejected",
            "option_index": 0,
            "operator_reason": "Worst case: 35-pax opposing corridors during 95% full office peak.",
        },
    ).json()["decision"]
    assert dec["action"] == "Rejected"
    assert dec["buses_allocated"] == 0
    assert "declined" in dec["stage_2_passenger_message"].lower()
