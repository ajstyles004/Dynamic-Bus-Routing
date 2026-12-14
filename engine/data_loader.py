"""
In-memory Transit Data & Artifact Loader for the Kolkata DRT Decision Engine.

Loads the 4 static route backbone files (including OSRM-enriched route_stops.csv),
cached OSRM map pairs, operational tables, and trained `.joblib` ML artifacts.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "datasets"
ARTIFACT_DIR = BASE_DIR / "artifacts" / "v1"
OSRM_CACHE_PATH = BASE_DIR / "scripts" / "osrm_route_cache.json"


def norm_key(text: str) -> str:
    """Normalize stop text for alias/canonical matching."""
    return re.sub(r"[^a-z0-9]+", " ", str(text).strip().lower()).strip()


@dataclass
class TransitContext:
    routes_df: pd.DataFrame
    stops_df: pd.DataFrame
    route_stops_df: pd.DataFrame
    aliases_df: pd.DataFrame
    static_cap_df: pd.DataFrame
    occupancy_df: pd.DataFrame
    historical_df: pd.DataFrame
    osrm_cache: dict[str, Any]

    # Fast indexes
    stops_by_id: dict[str, dict[str, Any]]
    stop_name_lookup: dict[str, str]  # normalized name or alias -> canonical stop_id
    static_by_route: dict[str, dict[str, Any]]
    route_dir_stops: dict[tuple[str, int], list[str]]
    route_dir_metrics: dict[tuple[str, int, str], tuple[float, float]]
    route_dir_totals: dict[tuple[str, int], tuple[float, float]]
    stop_to_routes: dict[str, list[str]]
    esplanade_routes: set[str]
    occ_exact: dict[tuple[str, str, str], int]
    occ_group_baseline: dict[tuple[str, str], int]
    hist_lookup: dict[tuple[str, str, str, str], dict[str, Any]]
    hist_od_priors: dict[tuple[str, str], dict[str, float]]
    global_acc_rate: float
    global_detour_cost: float
    route_seg_stats: dict[str, dict[str, float]]
    global_seg_stats: dict[str, float]
    selected_features: dict[str, list[str]]

    # Trained ML artifacts
    demand_scorer: Any
    demand_priority_bundle: Any
    feasibility_clf: Any
    detour_cost_reg: Any
    impact_bundle: Any
    route_ranker: Any


def load_transit_context(base_dir: Path = BASE_DIR) -> TransitContext:
    data_dir = base_dir / "datasets"
    backbone_dir = base_dir / "backbone" if (base_dir / "backbone").exists() else base_dir
    art_dir = base_dir / "artifacts" / "v1"
    cache_path = base_dir / "scripts" / "osrm_route_cache.json"

    routes_df = pd.read_csv(backbone_dir / "routes.csv")
    stops_df = pd.read_csv(backbone_dir / "stops.csv")
    route_stops_df = pd.read_csv(backbone_dir / "route_stops.csv").sort_values(
        ["route_id", "direction", "seq"]
    )
    aliases_df = pd.read_csv(backbone_dir / "stop_aliases.csv")
    static_cap_df = pd.read_csv(data_dir / "static_route_capacity_profiles.csv")
    occupancy_df = pd.read_csv(data_dir / "occupancy_profiles.csv")
    historical_df = pd.read_csv(data_dir / "historical_demand.csv")

    osrm_cache = (
        json.loads(cache_path.read_text(encoding="utf-8"))
        if cache_path.exists()
        else {}
    )

    stops_by_id = stops_df.set_index("stop_id").to_dict("index")
    stop_name_lookup: dict[str, str] = {}
    for sid, info in stops_by_id.items():
        stop_name_lookup[norm_key(info["stop_name"])] = sid
    for _, row in aliases_df.iterrows():
        canon = norm_key(row["stop_name"])
        al = norm_key(row["alias"])
        if canon in stop_name_lookup:
            stop_name_lookup[al] = stop_name_lookup[canon]

    static_by_route = static_cap_df.set_index("route_id").to_dict("index")

    route_dir_stops: dict[tuple[str, int], list[str]] = {}
    route_dir_metrics: dict[tuple[str, int, str], tuple[float, float]] = {}
    route_dir_totals: dict[tuple[str, int], tuple[float, float]] = {}
    stop_to_routes_set: dict[str, set[str]] = {}

    for (rid, d), grp in route_stops_df.groupby(["route_id", "direction"]):
        d_int = int(d)
        sids = grp["stop_id"].tolist()
        route_dir_stops[(rid, d_int)] = sids
        for _, r in grp.iterrows():
            sid = r["stop_id"]
            dist_s = float(r.get("dist_km_from_start", 0.0) or 0.0)
            time_s = float(r.get("travel_min_from_start", 0.0) or 0.0)
            route_dir_metrics[(rid, d_int, sid)] = (dist_s, time_s)
            stop_to_routes_set.setdefault(sid, set()).add(rid)
        route_dir_totals[(rid, d_int)] = (
            float(grp["dist_km_from_start"].iloc[-1]),
            float(grp["travel_min_from_start"].iloc[-1]),
        )

    stop_to_routes = {sid: sorted(rids) for sid, rids in stop_to_routes_set.items()}
    esplanade_routes = set(stop_to_routes.get("bus_esplanade", []))

    occ_exact: dict[tuple[str, str, str], int] = {}
    for _, r in occupancy_df.iterrows():
        occ_exact[(r["route_id"], r["time_slot"], r["day_type"])] = int(
            r["expected_occupancy_percent"]
        )

    occ_group_baseline: dict[tuple[str, str], int] = {}
    for (slot, dtype), grp in occupancy_df.groupby(["time_slot", "day_type"]):
        occ_group_baseline[(slot, dtype)] = int(
            round(grp["expected_occupancy_percent"].mean())
        )

    hist_lookup: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for _, r in historical_df.iterrows():
        key = (
            r["source_stop_id"],
            r["destination_stop_id"],
            r["time_of_day"],
            r["day_of_week"],
        )
        hist_lookup[key] = r.to_dict()

    hist_od_priors: dict[tuple[str, str], dict[str, float]] = {}
    for (s_id, d_id), grp in historical_df.groupby(["source_stop_id", "destination_stop_id"]):
        hist_od_priors[(str(s_id), str(d_id))] = {
            "hist_prior_acceptance_rate": float(grp["prior_acceptance_rate"].mean()),
            "hist_avg_detour_cost": float(grp["avg_detour_cost_score"].mean()),
            "hist_corridor_freq": float(grp["request_frequency"].mean()),
        }
    global_acc_rate = float(historical_df["prior_acceptance_rate"].mean())
    global_detour_cost = float(historical_df["avg_detour_cost_score"].mean())

    seg_df = pd.read_csv(data_dir / "stop_to_stop_segments.csv")
    route_seg_stats: dict[str, dict[str, float]] = {}
    for rid, grp in seg_df.groupby("route_id"):
        route_seg_stats[str(rid)] = {
            "route_avg_seg_km": float(grp["segment_distance_km"].mean()),
            "route_max_seg_km": float(grp["segment_distance_km"].max()),
            "route_avg_seg_min": float(grp["segment_travel_time_min"].mean()),
        }
    global_seg_stats = {
        "route_avg_seg_km": float(seg_df["segment_distance_km"].mean()),
        "route_max_seg_km": float(seg_df["segment_distance_km"].max()),
        "route_avg_seg_min": float(seg_df["segment_travel_time_min"].mean()),
    }

    selected_features = json.loads((art_dir / "selected_features.json").read_text(encoding="utf-8"))

    demand_scorer = joblib.load(art_dir / "demand_scorer.joblib")
    demand_priority_bundle = joblib.load(art_dir / "demand_priority_clf.joblib")
    feasibility_clf = joblib.load(art_dir / "feasibility_clf.joblib")
    detour_cost_reg = joblib.load(art_dir / "detour_cost_reg.joblib")
    impact_bundle = joblib.load(art_dir / "impact_clf.joblib")
    route_ranker = joblib.load(art_dir / "route_ranker.joblib")

    return TransitContext(
        routes_df=routes_df,
        stops_df=stops_df,
        route_stops_df=route_stops_df,
        aliases_df=aliases_df,
        static_cap_df=static_cap_df,
        occupancy_df=occupancy_df,
        historical_df=historical_df,
        osrm_cache=osrm_cache,
        stops_by_id=stops_by_id,
        stop_name_lookup=stop_name_lookup,
        static_by_route=static_by_route,
        route_dir_stops=route_dir_stops,
        route_dir_metrics=route_dir_metrics,
        route_dir_totals=route_dir_totals,
        stop_to_routes=stop_to_routes,
        esplanade_routes=esplanade_routes,
        occ_exact=occ_exact,
        occ_group_baseline=occ_group_baseline,
        hist_lookup=hist_lookup,
        hist_od_priors=hist_od_priors,
        global_acc_rate=global_acc_rate,
        global_detour_cost=global_detour_cost,
        route_seg_stats=route_seg_stats,
        global_seg_stats=global_seg_stats,
        selected_features=selected_features,
        demand_scorer=demand_scorer,
        demand_priority_bundle=demand_priority_bundle,
        feasibility_clf=feasibility_clf,
        detour_cost_reg=detour_cost_reg,
        impact_bundle=impact_bundle,
        route_ranker=route_ranker,
    )
