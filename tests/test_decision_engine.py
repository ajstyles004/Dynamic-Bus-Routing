"""
Comprehensive verification suite for the Hybrid DRT Decision Engine & ML Models.
Covers validation, Esplanade 233-route discovery, Office vs. Normal occupancy,
OSRM detour calculations, generalized split-route optimization, two-stage
notifications, adaptive learning, and ML 5-fold CV benchmark gates.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from engine.pipeline import TransitDecisionPipeline


@pytest.fixture(scope="module")
def pipeline() -> TransitDecisionPipeline:
    return TransitDecisionPipeline(BASE_DIR)


def test_esplanade_hub_coverage(pipeline: TransitDecisionPipeline) -> None:
    assert len(pipeline.ctx.esplanade_routes) == 246
    assert len(pipeline.ctx.static_by_route) == 618
    # Verify newdata operational attributes and net-new routes loaded cleanly
    assert "bus_ac_15" in pipeline.ctx.static_by_route
    assert "bus_e_6" in pipeline.ctx.static_by_route
    assert int(pipeline.ctx.static_by_route["bus_e_6"]["est_operating_cost_inr_per_km"]) == 54
    assert pipeline.ctx.static_by_route["bus_e_6"]["bus_access_class"] == "Major_Arterial_Only"


def test_stop_alias_normalization_and_validation_rejections(pipeline: TransitDecisionPipeline) -> None:
    batch = [
        {
            "request_id": "T_OK_1",
            "source_stop": "B.B.D. Bag",
            "destination_stop": "Karunamoyee",
            "number_of_passengers": 3,
            "preferred_detour_time": "14:20",
            "request_time": "2026-10-06 14:00",
        },
        {
            "request_id": "T_DUP_1",
            "source_stop": "Dalhousie",
            "destination_stop": "Saltlake Karunamoyee",
            "number_of_passengers": 3,
            "preferred_detour_time": "14:20",
            "request_time": "2026-10-06 14:02",
        },
        {
            "request_id": "T_BAD_STOP",
            "source_stop": "NonExistent Stop 999",
            "destination_stop": "Esplanade",
            "number_of_passengers": 2,
            "preferred_detour_time": "14:20",
        },
        {
            "request_id": "T_BAD_PAX",
            "source_stop": "Esplanade",
            "destination_stop": "Sealdah",
            "number_of_passengers": 0,
            "preferred_detour_time": "14:20",
        },
    ]
    out = pipeline.process_live_batch(batch)
    assert len(out["validated_requests"]) == 1
    assert out["validated_requests"][0].source_stop_id == "bus_dalhousie"
    assert out["validated_requests"][0].destination_stop_id == "bus_saltlake_karunamoyee"
    assert len(out["rejected_requests"]) == 3


def test_normal_vs_office_time_esplanade_multi_destination(pipeline: TransitDecisionPipeline) -> None:
    # Normal Time (14:15) -> 1-2% occupancy -> Feasible across multiple Esplanade routes
    normal_reqs = [
        {"request_id": "N1", "source_stop": "Esplanade", "destination_stop": "Sealdah", "number_of_passengers": 6, "preferred_detour_time": "14:15", "day_of_week": "Tuesday"},
        {"request_id": "N2", "source_stop": "Esplanade", "destination_stop": "Sodepur", "number_of_passengers": 8, "preferred_detour_time": "14:15", "day_of_week": "Tuesday"},
        {"request_id": "N3", "source_stop": "Esplanade", "destination_stop": "Belgharia", "number_of_passengers": 6, "preferred_detour_time": "14:15", "day_of_week": "Tuesday"},
    ]
    res_norm = pipeline.process_live_batch(normal_reqs)
    bundle_norm = res_norm["evaluated_clusters"][0]
    assert bundle_norm.cluster.total_passengers == 20
    assert bundle_norm.cluster.office_time_flag == 0
    feasible_norm = [c for c in bundle_norm.candidates if c.feasible_or_not == "Feasible"]
    assert len(feasible_norm) >= 2
    assert all(c.expected_occupancy_percent <= 10 for c in feasible_norm)
    assert any(o.option_type == "Split-Route" for o in bundle_norm.recommended_options)
    assert "contacted based on demand" in bundle_norm.stage_1_notifications["passenger_message"]

    # Office Time (18:15) -> ~95-99% occupancy -> Regular service Not Feasible
    office_reqs = [
        {"request_id": "O1", "source_stop": "Esplanade", "destination_stop": "Sealdah", "number_of_passengers": 6, "preferred_detour_time": "18:15", "day_of_week": "Wednesday"},
        {"request_id": "O2", "source_stop": "Esplanade", "destination_stop": "Sodepur", "number_of_passengers": 8, "preferred_detour_time": "18:15", "day_of_week": "Wednesday"},
        {"request_id": "O3", "source_stop": "Esplanade", "destination_stop": "Belgharia", "number_of_passengers": 6, "preferred_detour_time": "18:15", "day_of_week": "Wednesday"},
    ]
    res_off = pipeline.process_live_batch(office_reqs)
    bundle_off = res_off["evaluated_clusters"][0]
    assert bundle_off.cluster.office_time_flag == 1
    assert all(c.expected_occupancy_percent >= 90 for c in bundle_off.candidates)
    assert all(c.feasible_or_not == "Not Feasible" for c in bundle_off.candidates)
    assert bundle_off.recommended_options[0].option_type == "Unfeasible"
    assert bundle_off.recommended_options[0].relief_bus_recommended is True
    assert bundle_off.recommended_options[1].option_type == "Relief-Bus"
    assert bundle_off.recommended_options[1].total_buses >= 1


def test_generalized_other_esplanade_corridors_and_split(pipeline: TransitDecisionPipeline) -> None:
    # Divergent Esplanade corridors NOT using Route 78: Garia (South) + Howrah Station (West)
    reqs = [
        {"request_id": "G1", "source_stop": "Esplanade", "destination_stop": "Jadavpur 8B", "number_of_passengers": 12, "preferred_detour_time": "13:30", "day_of_week": "Thursday"},
        {"request_id": "G2", "source_stop": "Esplanade", "destination_stop": "Howrah Station", "number_of_passengers": 14, "preferred_detour_time": "13:30", "day_of_week": "Thursday"},
    ]
    res = pipeline.process_live_batch(reqs)
    bundle = res["evaluated_clusters"][0]
    feasible = [c for c in bundle.candidates if c.feasible_or_not == "Feasible"]
    assert len(feasible) >= 2
    # Should discover AC/WBTC/Private Esplanade routes (not bus_78) and offer a Split-Route option
    assert any(o.option_type == "Split-Route" for o in bundle.recommended_options)
    top = bundle.recommended_options[0]
    assert top.primary_route_id != "bus_78"


def test_stage2_operator_decision_and_adaptive_learning(pipeline: TransitDecisionPipeline) -> None:
    reqs = [
        {"request_id": "L1", "source_stop": "Esplanade", "destination_stop": "Park Street", "number_of_passengers": 4, "preferred_detour_time": "15:00", "day_of_week": "Friday"},
        {"request_id": "L2", "source_stop": "Esplanade", "destination_stop": "Gariahat", "number_of_passengers": 5, "preferred_detour_time": "15:00", "day_of_week": "Friday"},
    ]
    res = pipeline.process_live_batch(reqs)
    bundle = res["evaluated_clusters"][0]
    key = ("bus_esplanade", "bus_gariahat", "11:00-16:30", "Friday")
    prev_freq = int(pipeline.ctx.hist_lookup[key]["request_frequency"]) if key in pipeline.ctx.hist_lookup else 0

    dec = pipeline.apply_operator_decision(
        bundle,
        action="Approved",
        option_index=0,
        operator_reason="Low normal-time occupancy; approved",
    )
    assert dec.buses_allocated >= 1
    assert "allotted" in dec.stage_2_passenger_message.lower()
    assert int(pipeline.ctx.hist_lookup[key]["request_frequency"]) == prev_freq + 1


def test_ml_cv_benchmarks_meet_acceptance_gates() -> None:
    metrics_path = BASE_DIR / "artifacts" / "v1" / "metrics_report.json"
    assert metrics_path.exists(), "Run ml_pipeline/train_models.py first"
    m = json.loads(metrics_path.read_text(encoding="utf-8"))

    best_dem_reg = m["demand_score_regression"]["selected_model"]
    assert m["demand_score_regression"]["candidates"][best_dem_reg]["rmse"] <= 0.06

    best_dem_clf = m["demand_priority_classification"]["selected_model"]
    assert m["demand_priority_classification"]["candidates"][best_dem_clf]["roc_auc_ovr"] >= 0.88

    best_fea = m["feasibility_classification"]["selected_model"]
    assert m["feasibility_classification"]["candidates"][best_fea]["f1"] >= 0.92

    best_det = m["detour_cost_regression"]["selected_model"]
    assert m["detour_cost_regression"]["candidates"][best_det]["mae"] <= 0.25

    assert m["impact_classification"]["weighted_f1"] >= 0.90

    best_rnk = m["operator_acceptance_ranker"]["selected_model"]
    assert m["operator_acceptance_ranker"]["candidates"][best_rnk]["roc_auc"] >= 0.82


def test_all_10_datasets_preprocessed_and_feature_selected() -> None:
    art_dir = BASE_DIR / "artifacts" / "v1"
    prep_summary = json.loads((art_dir / "preprocessed_summary.json").read_text(encoding="utf-8"))
    fs_report = json.loads((art_dir / "feature_selection_report.json").read_text(encoding="utf-8"))
    selected = json.loads((art_dir / "selected_features.json").read_text(encoding="utf-8"))

    assert len(prep_summary["datasets_collected"]["created_datasets"]) == 10
    assert prep_summary["preprocessing"]["rejected_or_invalid_requests_filtered"] >= 10
    assert prep_summary["preprocessing"]["alias_spellings_normalized"] >= 1

    for task in ["demand_scoring", "feasibility_prediction", "detour_and_impact", "operator_acceptance_ranker"]:
        assert 1 <= fs_report[task]["selected_count"] < fs_report[task]["candidate_count"]
        assert selected[task] == fs_report[task]["selected_features"]


def test_newly_integrated_express_and_it_park_routes(pipeline: TransitDecisionPipeline) -> None:
    # Test newly added Express/IT routes from newdata (Esplanade -> Bantala IT Park via AC-15)
    res = pipeline.process_live_batch(
        [
            {
                "request_id": "NEW_RT_1",
                "source_stop": "Esplanade",
                "destination_stop": "Bantala IT Park",
                "number_of_passengers": 10,
                "preferred_detour_time": "14:20",
                "day_of_week": "Tuesday",
            }
        ]
    )
    bundle = res["evaluated_clusters"][0]
    feasible_rids = {c.route_id for c in bundle.candidates if c.feasible_or_not == "Feasible"}
    assert "bus_ac_15" in feasible_rids
    top = bundle.recommended_options[0]
    assert top.option_type == "Single-Route"
    assert top.estimated_extra_cost_inr >= 0.0
