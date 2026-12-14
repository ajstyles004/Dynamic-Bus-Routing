"""
Data Collection, Cleaning, Preprocessing & Multi-Dataset Feature Engineering.

Consolidates ALL 4 static route backbone CSVs and ALL 10 newly created datasets
(`datasets/*.csv`):
1.  passenger_requests.csv            (raw request cleaning, alias resolution, deduplication)
2.  static_route_capacity_profiles.csv (route capacity, mode, headway, corridor zone)
3.  stop_to_stop_segments.csv         (per-route OSRM segment distance/time stats)
4.  occupancy_profiles.csv            (time-slot load factors & available capacity factor)
5.  demand_clusters.csv               (aggregated demand clusters)
6.  feasibility_results.csv           (feasibility evaluations)
7.  detour_costs.csv                  (OSRM detour lengths, times, penalties, impact)
8.  operator_decisions.csv            (human-in-the-loop approvals/rejections)
9.  historical_demand.csv             (corridor recurrence & prior acceptance rates)
10. commuter_survey_responses.csv     (survey-derived willingness & detour tolerance priors)

Saves a complete preprocessing audit to `artifacts/v1/preprocessed_summary.json`.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "datasets"


def _norm_key(text: object) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").strip().lower()).strip()


def _count_dests(breakdown: object) -> int:
    if pd.isna(breakdown) or not str(breakdown).strip():
        return 1
    return len([p for p in str(breakdown).split(";") if p.strip()])


@dataclass
class PreprocessedDatasets:
    audit_summary: Dict
    clean_requests: pd.DataFrame
    demand_df: pd.DataFrame
    feasibility_df: pd.DataFrame
    detour_df: pd.DataFrame
    ranker_df: pd.DataFrame
    route_seg_stats: pd.DataFrame
    survey_priors_by_period: Dict[str, Dict[str, float]]


def load_and_preprocess_all(
    base_dir: Path = BASE_DIR,
    db_path: Optional[Path] = None,
) -> PreprocessedDatasets:
    data_dir = base_dir / "datasets"
    backbone_dir = base_dir / "backbone" if (base_dir / "backbone").exists() else base_dir

    # ------------------------------------------------------------------
    # STAGE 1: DATA COLLECTION (All 4 backbone + All 10 created datasets)
    #          Reads live operational tables from SQLite when `db_path` exists.
    # ------------------------------------------------------------------
    routes = pd.read_csv(backbone_dir / "routes.csv")
    stops = pd.read_csv(backbone_dir / "stops.csv")
    route_stops = pd.read_csv(backbone_dir / "route_stops.csv")
    aliases = pd.read_csv(backbone_dir / "stop_aliases.csv")

    if db_path is not None and Path(db_path).exists():
        with sqlite3.connect(db_path) as conn:
            req_raw = pd.read_sql_query("SELECT * FROM requests", conn).fillna("")
            srp = pd.read_csv(data_dir / "static_route_capacity_profiles.csv")
            seg = pd.read_sql_query("SELECT * FROM stop_to_stop_segments", conn)
            occ = pd.read_sql_query("SELECT * FROM occupancy_profiles", conn)
            clu = pd.read_sql_query("SELECT * FROM demand_clusters", conn)
            fea = pd.read_sql_query("SELECT * FROM feasibility_results", conn).fillna("")
            det = pd.read_sql_query("SELECT * FROM detour_costs", conn)
            dec = pd.read_sql_query("SELECT * FROM operator_decisions", conn)
            his = pd.read_sql_query("SELECT * FROM historical_demand", conn)
            sur = pd.read_csv(data_dir / "commuter_survey_responses.csv", keep_default_na=False)
        data_source_mode = f"sqlite:{Path(db_path).name}"
    else:
        req_raw = pd.read_csv(data_dir / "passenger_requests.csv", keep_default_na=False)
        srp = pd.read_csv(data_dir / "static_route_capacity_profiles.csv")
        seg = pd.read_csv(data_dir / "stop_to_stop_segments.csv")
        occ = pd.read_csv(data_dir / "occupancy_profiles.csv")
        clu = pd.read_csv(data_dir / "demand_clusters.csv")
        fea = pd.read_csv(data_dir / "feasibility_results.csv", keep_default_na=False)
        det = pd.read_csv(data_dir / "detour_costs.csv")
        dec = pd.read_csv(data_dir / "operator_decisions.csv")
        his = pd.read_csv(data_dir / "historical_demand.csv")
        sur = pd.read_csv(data_dir / "commuter_survey_responses.csv", keep_default_na=False)
        data_source_mode = "csv"

    collection_counts = {
        "backbone": {
            "routes.csv": len(routes),
            "route_stops.csv": len(route_stops),
            "stops.csv": len(stops),
            "stop_aliases.csv": len(aliases),
        },
        "created_datasets": {
            "passenger_requests.csv": len(req_raw),
            "static_route_capacity_profiles.csv": len(srp),
            "stop_to_stop_segments.csv": len(seg),
            "occupancy_profiles.csv": len(occ),
            "demand_clusters.csv": len(clu),
            "feasibility_results.csv": len(fea),
            "detour_costs.csv": len(det),
            "operator_decisions.csv": len(dec),
            "historical_demand.csv": len(his),
            "commuter_survey_responses.csv": len(sur),
        },
    }

    # ------------------------------------------------------------------
    # STAGE 2: DATA CLEANING & PREPROCESSING
    # ------------------------------------------------------------------
    # 2A. Stop normalization lookup (stops + stop_aliases)
    stop_name_lookup: Dict[str, str] = {}
    for _, r in stops.iterrows():
        stop_name_lookup[_norm_key(r["stop_name"])] = str(r["stop_id"])
    for _, r in aliases.iterrows():
        c_key = _norm_key(r["stop_name"])
        a_key = _norm_key(r["alias"])
        if c_key in stop_name_lookup:
            stop_name_lookup[a_key] = stop_name_lookup[c_key]

    # 2B. Clean passenger_requests.csv
    req = req_raw.copy()
    req["resolved_src_id"] = req["source_stop"].apply(lambda x: stop_name_lookup.get(_norm_key(x), ""))
    req["resolved_dst_id"] = req["destination_stop"].apply(lambda x: stop_name_lookup.get(_norm_key(x), ""))
    req["alias_resolved_flag"] = (
        (req["source_stop"].str.lower().str.strip() != req["source_stop_id"].map(stops.set_index("stop_id")["stop_name"]).fillna("").str.lower().str.strip())
        | (req["destination_stop"].str.lower().str.strip() != req["destination_stop_id"].map(stops.set_index("stop_id")["stop_name"]).fillna("").str.lower().str.strip())
    ).astype(int)

    # Filter out invalid stops, pax <= 0, identical OD, or rejected rows
    valid_mask = (
        (req["resolved_src_id"] != "")
        & (req["resolved_dst_id"] != "")
        & (req["resolved_src_id"] != req["resolved_dst_id"])
        & (pd.to_numeric(req["number_of_passengers"], errors="coerce").fillna(0) > 0)
        & (req["request_status"] != "rejected")
    )
    req_clean = req[valid_mask].copy()
    before_dedup = len(req_clean)
    req_clean = req_clean.drop_duplicates(
        subset=["resolved_src_id", "resolved_dst_id", "request_time", "number_of_passengers"]
    ).copy()
    req_clean["req_hour"] = pd.to_datetime(req_clean["request_time"], errors="coerce").dt.hour.fillna(12).astype(int)

    # 2C. Aggregate request-level features per cluster from passenger_requests.csv
    req_cluster_agg = (
        req_clean[req_clean["cluster_id"] != ""]
        .groupby("cluster_id")
        .agg(
            req_mean_pax=("number_of_passengers", "mean"),
            req_max_pax=("number_of_passengers", "max"),
            req_alias_ratio=("alias_resolved_flag", "mean"),
            req_mean_hour=("req_hour", "mean"),
        )
        .reset_index()
    )

    # 2D. Aggregate route-level OSRM segment statistics from stop_to_stop_segments.csv
    route_seg_stats = (
        seg.groupby("route_id")
        .agg(
            route_avg_seg_km=("segment_distance_km", "mean"),
            route_max_seg_km=("segment_distance_km", "max"),
            route_avg_seg_min=("segment_travel_time_min", "mean"),
        )
        .reset_index()
    )

    # Fallback network-wide segment averages for routes outside the 49 segment-cached routes
    global_seg_km = float(seg["segment_distance_km"].mean())
    global_seg_max = float(seg["segment_distance_km"].max())
    global_seg_min = float(seg["segment_travel_time_min"].mean())

    # 2E. Extract commuter survey priors from commuter_survey_responses.csv
    sur_proc = sur.copy()
    sur_proc["is_willing"] = sur_proc["would_use_diversion_service"].isin(["Definitely yes", "Probably yes"]).astype(float)
    sur_proc["is_crowded"] = sur_proc["crowding_frequency"].isin(["Always", "Often"]).astype(float)
    dist_map = {
        "No additional distance": 0.0,
        "Less than 1 km": 0.8,
        "1–2 km": 1.5,
        "2–3 km": 2.5,
        "It depends on the journey": 1.8,
    }
    sur_proc["tol_km"] = sur_proc["reasonable_diversion_distance"].map(dist_map).fillna(1.5)
    sur_proc["period_bucket"] = sur_proc["most_useful_time_period"].apply(
        lambda x: "Office Time" if "peak" in str(x).lower() else "Normal Time"
    )
    survey_priors_by_period: Dict[str, Dict[str, float]] = {}
    for p_bkt, grp in sur_proc.groupby("period_bucket"):
        survey_priors_by_period[str(p_bkt)] = {
            "survey_willingness_rate": round(float(grp["is_willing"].mean()), 3),
            "survey_crowding_rate": round(float(grp["is_crowded"].mean()), 3),
            "survey_tolerable_detour_km": round(float(grp["tol_km"].mean()), 3),
        }

    # 2F. Aggregate historical corridor priors from historical_demand.csv
    his_od = (
        his.groupby(["source_stop_id", "destination_stop_id"])
        .agg(
            hist_prior_acceptance_rate=("prior_acceptance_rate", "mean"),
            hist_avg_detour_cost=("avg_detour_cost_score", "mean"),
            hist_corridor_freq=("request_frequency", "mean"),
        )
        .reset_index()
    )
    global_acc = float(his["prior_acceptance_rate"].mean())
    global_det_cost = float(his["avg_detour_cost_score"].mean())

    # 2G. Occupancy profile lookup enrichment
    occ_slot_avg = (
        occ.groupby(["time_slot", "day_type"])
        .agg(slot_avail_cap_factor=("available_capacity_factor", "mean"))
        .reset_index()
    )

    # ------------------------------------------------------------------
    # STAGE 3: MULTI-DATASET FEATURE ENGINEERING
    # ------------------------------------------------------------------
    # 3A. Demand Scoring Dataset (clusters + passenger_requests + historical_demand + survey)
    demand_df = (
        clu.merge(req_cluster_agg, on="cluster_id", how="left")
        .merge(
            his_od,
            left_on=["source_stop_id", "destination_stop_id"],
            right_on=["source_stop_id", "destination_stop_id"],
            how="left",
        )
    )
    demand_df["req_mean_pax"] = demand_df["req_mean_pax"].fillna(demand_df["total_passengers"] / demand_df["request_count"].clip(lower=1))
    demand_df["req_max_pax"] = demand_df["req_max_pax"].fillna(demand_df["total_passengers"])
    demand_df["req_alias_ratio"] = demand_df["req_alias_ratio"].fillna(0.0)
    demand_df["req_mean_hour"] = demand_df["req_mean_hour"].fillna(14.0)
    demand_df["hist_prior_acceptance_rate"] = demand_df["hist_prior_acceptance_rate"].fillna(global_acc)
    demand_df["hist_avg_detour_cost"] = demand_df["hist_avg_detour_cost"].fillna(global_det_cost)
    demand_df["hist_corridor_freq"] = demand_df["hist_corridor_freq"].fillna(demand_df["historical_demand_freq"])
    demand_df["esplanade_hub_flag"] = (
        (demand_df["source_stop_id"] == "bus_esplanade")
        | (demand_df["destination_stop_id"] == "bus_esplanade")
    ).astype(int)
    demand_df["unique_dest_count"] = demand_df["destination_breakdown"].apply(_count_dests)
    demand_df["pax_per_request_ratio"] = (demand_df["total_passengers"] / demand_df["request_count"].clip(lower=1)).round(3)
    demand_df["survey_willingness_rate"] = demand_df["requested_time_period"].map(
        lambda p: survey_priors_by_period.get(p, {}).get("survey_willingness_rate", 0.72)
    )
    demand_df["survey_crowding_rate"] = demand_df["requested_time_period"].map(
        lambda p: survey_priors_by_period.get(p, {}).get("survey_crowding_rate", 0.50)
    )

    # 3B. Feasibility Dataset (feasibility_results + demand_clusters + static_route_capacity + segments + occupancy + survey)
    feasibility_df = (
        fea.merge(
            demand_df[
                [
                    "cluster_id",
                    "total_passengers",
                    "request_count",
                    "office_time_flag",
                    "demand_score",
                    "cluster_time_window",
                    "day_type",
                    "requested_time_period",
                    "esplanade_hub_flag",
                    "hist_prior_acceptance_rate",
                    "survey_willingness_rate",
                ]
            ],
            on="cluster_id",
            how="left",
        )
        .merge(
            srp[
                [
                    "route_id",
                    "route_type",
                    "corridor_zone",
                    "total_capacity",
                    "seating_capacity",
                    "headway_min_peak",
                    "estimated_route_length_km",
                    "estimated_route_time_min",
                ]
            ],
            on="route_id",
            how="left",
        )
        .merge(route_seg_stats, on="route_id", how="left")
        .merge(
            occ_slot_avg,
            left_on=["cluster_time_window", "day_type"],
            right_on=["time_slot", "day_type"],
            how="left",
        )
    )
    feasibility_df["route_avg_seg_km"] = feasibility_df["route_avg_seg_km"].fillna(global_seg_km)
    feasibility_df["route_max_seg_km"] = feasibility_df["route_max_seg_km"].fillna(global_seg_max)
    feasibility_df["route_avg_seg_min"] = feasibility_df["route_avg_seg_min"].fillna(global_seg_min)
    feasibility_df["slot_avail_cap_factor"] = feasibility_df["slot_avail_cap_factor"].fillna(
        1.0 - feasibility_df["expected_occupancy_percent"] / 100.0
    )
    feasibility_df["seat_margin"] = feasibility_df["available_seats_estimate"] - feasibility_df["total_passengers"]
    feasibility_df["occupancy_headroom_ratio"] = (
        feasibility_df["available_seats_estimate"] / feasibility_df["total_capacity"].clip(lower=1)
    ).round(4)

    # 3C. Detour Cost & Impact Dataset (detour_costs + feasibility_results + static_route_capacity + segments)
    detour_df = (
        det.merge(
            fea[["feasibility_id", "expected_occupancy_percent", "available_seats_estimate", "estimated_wait_time_min"]],
            on="feasibility_id",
            how="left",
        )
        .merge(
            srp[["route_id", "route_type", "total_capacity", "headway_min_peak"]],
            on="route_id",
            how="left",
        )
        .merge(route_seg_stats, on="route_id", how="left")
    )
    detour_df["route_avg_seg_km"] = detour_df["route_avg_seg_km"].fillna(global_seg_km)
    detour_df["route_avg_seg_min"] = detour_df["route_avg_seg_min"].fillna(global_seg_min)
    detour_df["detour_distance_ratio"] = (detour_df["extra_distance_km"] / detour_df["original_route_length_km"].clip(lower=1.0)).round(4)
    detour_df["detour_time_ratio"] = (detour_df["extra_time_min"] / detour_df["original_route_time_min"].clip(lower=1.0)).round(4)

    # 3D. Operator Acceptance / Ranker Dataset (operator_decisions + feasibility + detour + clusters + history + survey)
    ranker_df = (
        dec.merge(
            feasibility_df[
                [
                    "feasibility_id",
                    "cluster_id",
                    "feasibility_score",
                    "expected_occupancy_percent",
                    "available_seats_estimate",
                    "buses_needed_estimate",
                    "estimated_wait_time_min",
                    "route_type",
                    "total_capacity",
                    "headway_min_peak",
                    "seat_margin",
                    "occupancy_headroom_ratio",
                    "esplanade_hub_flag",
                    "hist_prior_acceptance_rate",
                    "survey_willingness_rate",
                    "total_passengers",
                    "office_time_flag",
                    "demand_score",
                ]
            ],
            on=["feasibility_id", "cluster_id"],
            how="left",
        )
        .merge(
            det[["feasibility_id", "detour_cost_score", "extra_distance_km", "extra_time_min", "impact_level"]],
            on="feasibility_id",
            how="left",
        )
        .merge(
            clu[["cluster_id", "historical_demand_freq"]],
            on="cluster_id",
            how="left",
        )
    )

    audit_summary = {
        "data_source_mode": data_source_mode,
        "datasets_collected": collection_counts,
        "preprocessing": {
            "raw_passenger_requests": len(req_raw),
            "rejected_or_invalid_requests_filtered": int((~valid_mask).sum()),
            "duplicates_removed": int(before_dedup - len(req_clean)),
            "clean_valid_requests": len(req_clean),
            "alias_spellings_normalized": int(req_clean["alias_resolved_flag"].sum()),
            "survey_priors_by_period": survey_priors_by_period,
            "route_segment_coverage_routes": int(len(route_seg_stats)),
        },
        "engineered_table_shapes": {
            "demand_df": list(demand_df.shape),
            "feasibility_df": list(feasibility_df.shape),
            "detour_df": list(detour_df.shape),
            "ranker_df": list(ranker_df.shape),
        },
    }

    art_dir = base_dir / "artifacts" / "v1"
    art_dir.mkdir(parents=True, exist_ok=True)
    (art_dir / "preprocessed_summary.json").write_text(
        json.dumps(audit_summary, indent=2), encoding="utf-8"
    )

    return PreprocessedDatasets(
        audit_summary=audit_summary,
        clean_requests=req_clean,
        demand_df=demand_df,
        feasibility_df=feasibility_df,
        detour_df=detour_df,
        ranker_df=ranker_df,
        route_seg_stats=route_seg_stats,
        survey_priors_by_period=survey_priors_by_period,
    )


if __name__ == "__main__":
    prep = load_and_preprocess_all()
    print(json.dumps(prep.audit_summary, indent=2))
