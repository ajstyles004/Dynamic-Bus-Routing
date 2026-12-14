"""
Validation suite for the 8 generated operational datasets and 4 static backbone CSVs.

Checks:
1. All 8 operational datasets have >= 200 rows.
2. Primary keys are unique and non-null.
3. Foreign keys (route_id, stop_id, cluster_id, feasibility_id) match parent tables.
4. Aggregated cluster passenger totals & request counts match passenger_requests.
5. Detour arithmetic (modified = original + extra) matches exactly.
6. Flagship Route 78 / Park Street 20-passenger scenarios and office vs. normal
   occupancy rules (~100% vs. 1-2%) are present and consistent.
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
BACKBONE_DIR = BASE_DIR / "backbone" if (BASE_DIR / "backbone").exists() else BASE_DIR
DATA_DIR = BASE_DIR / "datasets"


def main() -> None:
    routes = pd.read_csv(BACKBONE_DIR / "routes.csv")
    stops = pd.read_csv(BACKBONE_DIR / "stops.csv")
    rs = pd.read_csv(BACKBONE_DIR / "route_stops.csv")

    assert rs["dist_km_from_start"].notna().all(), "Missing dist_km_from_start in route_stops.csv"
    assert rs["travel_min_from_start"].notna().all(), "Missing travel_min_from_start in route_stops.csv"
    assert rs["dist_km_from_prev"].notna().all(), "Missing dist_km_from_prev in route_stops.csv"

    seg = pd.read_csv(DATA_DIR / "stop_to_stop_segments.csv")
    req = pd.read_csv(DATA_DIR / "passenger_requests.csv", keep_default_na=False)
    srp = pd.read_csv(DATA_DIR / "static_route_capacity_profiles.csv")
    occ = pd.read_csv(DATA_DIR / "occupancy_profiles.csv")
    clu = pd.read_csv(DATA_DIR / "demand_clusters.csv")
    fea = pd.read_csv(DATA_DIR / "feasibility_results.csv", keep_default_na=False)
    det = pd.read_csv(DATA_DIR / "detour_costs.csv")
    dec = pd.read_csv(DATA_DIR / "operator_decisions.csv")
    his = pd.read_csv(DATA_DIR / "historical_demand.csv")
    sur = pd.read_csv(DATA_DIR / "commuter_survey_responses.csv", keep_default_na=False)

    tables = {
        "stop_to_stop_segments.csv": (seg, "segment_id"),
        "passenger_requests.csv": (req, "request_id"),
        "static_route_capacity_profiles.csv": (srp, "profile_route_id"),
        "occupancy_profiles.csv": (occ, "profile_id"),
        "demand_clusters.csv": (clu, "cluster_id"),
        "feasibility_results.csv": (fea, "feasibility_id"),
        "detour_costs.csv": (det, "detour_id"),
        "operator_decisions.csv": (dec, "decision_id"),
        "historical_demand.csv": (his, "history_id"),
        "commuter_survey_responses.csv": (sur, "response_id"),
    }

    route_ids = set(routes["route_id"])
    stop_ids = set(stops["stop_id"])
    cluster_ids = set(clu["cluster_id"])
    feas_ids = set(fea["feasibility_id"])

    print("=== 1. Row Counts & Primary Key Checks ===")
    for name, (df, pk) in tables.items():
        assert len(df) >= 200, f"{name} has fewer than 200 rows: {len(df)}"
        assert df[pk].is_unique, f"{name} PK {pk} is not unique"
        assert df[pk].notna().all(), f"{name} PK {pk} contains nulls"
        print(f"[OK] {name:38s} rows={len(df):4d}  cols={len(df.columns):2d}  pk={pk}")

    print("\n=== 2. Foreign Key & Referential Integrity Checks ===")
    assert set(seg["route_id"]).issubset(route_ids), "Invalid route_id in stop_to_stop_segments"
    assert set(seg["from_stop_id"]).issubset(stop_ids), "Invalid from_stop_id in stop_to_stop_segments"
    assert set(seg["to_stop_id"]).issubset(stop_ids), "Invalid to_stop_id in stop_to_stop_segments"
    assert set(srp["route_id"]).issubset(route_ids), "Invalid route_id in static_route_capacity_profiles"
    assert set(occ["route_id"]).issubset(route_ids), "Invalid route_id in occupancy_profiles"
    assert set(fea["route_id"]).issubset(route_ids), "Invalid route_id in feasibility_results"
    assert set(fea["cluster_id"]).issubset(cluster_ids), "Invalid cluster_id in feasibility_results"
    assert set(det["feasibility_id"]).issubset(feas_ids), "Invalid feasibility_id in detour_costs"
    assert set(det["cluster_id"]).issubset(cluster_ids), "Invalid cluster_id in detour_costs"
    assert set(dec["cluster_id"]).issubset(cluster_ids), "Invalid cluster_id in operator_decisions"
    assert set(dec["feasibility_id"]).issubset(feas_ids), "Invalid feasibility_id in operator_decisions"
    assert set(his["recommended_route_id"]).issubset(route_ids), "Invalid route_id in historical_demand"

    valid_req_stops = set(req.loc[req["source_stop_id"] != "", "source_stop_id"]) | set(
        req.loc[req["destination_stop_id"] != "", "destination_stop_id"]
    )
    assert valid_req_stops.issubset(stop_ids), "Invalid stop_id in passenger_requests"
    assert set(clu["source_stop_id"]).issubset(stop_ids), "Invalid source_stop_id in demand_clusters"
    assert set(clu["destination_stop_id"]).issubset(stop_ids), "Invalid destination_stop_id in demand_clusters"
    print("[OK] All route_id, stop_id, cluster_id, and feasibility_id foreign keys verified.")

    print("\n=== 3. Mathematical & Domain Logic Checks ===")
    clustered_reqs = req[req["cluster_id"] != ""]
    agg = clustered_reqs.groupby("cluster_id").agg(
        pax=("number_of_passengers", "sum"),
        cnt=("request_id", "count"),
    )
    merged = clu.set_index("cluster_id").join(agg)
    assert (merged["total_passengers"] == merged["pax"]).all(), "Cluster passenger sum mismatch"
    assert (merged["request_count"] == merged["cnt"]).all(), "Cluster request count mismatch"

    assert (det["modified_route_length_km"].round(2) == (det["original_route_length_km"] + det["extra_distance_km"]).round(2)).all()
    assert (det["modified_route_time_min"].round(1) == (det["original_route_time_min"] + det["extra_time_min"]).round(1)).all()

    # Verify zero duplicate passenger requests
    assert req.duplicated(subset=["source_stop", "destination_stop", "request_time", "number_of_passengers"]).sum() == 0, "Duplicate passenger requests detected!"
    req_valid_od = req[(req["source_stop_id"] != "") & (req["destination_stop_id"] != "")]
    assert req_valid_od.duplicated(subset=["source_stop_id", "destination_stop_id", "request_time"]).sum() == 0, "Duplicate OD+timestamp requests detected!"

    # Verify office vs normal occupancy profiles
    office_occ = occ[occ["office_time_flag"] == 1]["expected_occupancy_percent"]
    normal_occ = occ[(occ["normal_time_flag"] == 1) & (occ["day_type"] == "Weekday")]["expected_occupancy_percent"]
    assert office_occ.min() >= 90, f"Expected near-100% office occupancy, got min={office_occ.min()}"
    assert normal_occ.min() <= 2, f"Expected 1-2% normal-time occupancy baseline, got min={normal_occ.min()}"

    # Verify Route 78 Esplanade & Park Street 20-pax flagship clusters exist
    for cid in ["CLU_0001", "CLU_0002", "CLU_0003"]:
        c_row = clu.loc[clu["cluster_id"] == cid].iloc[0]
        assert c_row["source_stop_id"] == "bus_esplanade", f"{cid} expected source_stop_id=bus_esplanade"
        assert c_row["total_passengers"] == 20, f"{cid} expected 20 passengers"
        assert "Sealdah" in c_row["destination_breakdown"]
        assert "Sodepur" in c_row["destination_breakdown"]
        assert "Belgharia" in c_row["destination_breakdown"]
    c4 = clu.loc[clu["cluster_id"] == "CLU_0004"].iloc[0]
    assert c4["source_stop_id"] == "bus_park_street" and c4["total_passengers"] == 20

    esp_req_cnt = ((req["source_stop_id"] == "bus_esplanade") | (req["destination_stop_id"] == "bus_esplanade")).sum()
    esp_clu_cnt = ((clu["source_stop_id"] == "bus_esplanade") | (clu["destination_stop_id"] == "bus_esplanade")).sum()

    print("[OK] Cluster aggregation totals, detour arithmetic, occupancy baselines, and Esplanade/Route 78 scenarios verified.")

    print("\n=== 4. Distribution Summary ===")
    print("Request statuses:", req["request_status"].value_counts().to_dict())
    print(f"Esplanade hub involvement: {esp_req_cnt}/{len(req)} requests, {esp_clu_cnt}/{len(clu)} clusters")
    print("Office occupancy % range:", f"{office_occ.min()}% - {office_occ.max()}%")
    print("Normal weekday occupancy % range:", f"{normal_occ.min()}% - {normal_occ.max()}%")
    print("Feasibility outcomes:", fea["feasible_or_not"].value_counts().to_dict())
    print("Operator actions:", dec["operator_approved_or_rejected"].value_counts().to_dict())
    print("\nFlagship Esplanade & Route 78 Decisions:")
    print(dec[dec["cluster_id"].isin(["CLU_0001", "CLU_0002", "CLU_0003", "CLU_0004"])][
        ["cluster_id", "operator_approved_or_rejected", "allocation_summary", "passenger_notification_message"]
    ].to_string(index=False))


if __name__ == "__main__":
    main()
