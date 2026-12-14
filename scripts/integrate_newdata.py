"""
Integrate validated assets from `newdata/data/esplanade_bus_routes_50.csv` cleanly
into the core project datasets without overwriting existing verified OSRM distances
or calibrated survey/occupancy rules:

1. Backfills missing stop coordinates in `stops.csv` from `esplanade_bus_routes_50.csv`
   and adds any missing stops for the 13 net-new routes.
2. Appends the 13 net-new Esplanade routes (e.g. `AC-15`, `E-6`, `E-7`, `E-12`..`E-15`,
   `L1`, `L3E`, `2/1`, `2B`, `30`, `34`) into `routes.csv`, bidirectional `route_stops.csv`,
   and `datasets/static_route_capacity_profiles.csv`.
3. Enriches ALL routes in `datasets/static_route_capacity_profiles.csv` with per-route
   access class, operating cost (INR/km), detour caps (`max_detour_distance_km`,
   `max_detour_time_min`, `max_lateral_deviation_km`, `max_onboard_delay_min`), equity tier,
   connectivity gap index, congestion risk, and uncertainty buffer.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
NEW_CSV = (
    BASE_DIR / "backbone" / "esplanade_bus_routes_50.csv"
    if (BASE_DIR / "backbone" / "esplanade_bus_routes_50.csv").exists()
    else BASE_DIR / "newdata" / "data" / "esplanade_bus_routes_50.csv"
)


def norm_key(text: object) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").strip().lower()).strip()


def slug_id(prefix: str, text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")
    return f"{prefix}_{slug}"


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


OP_TYPE_MAP = {
    "WBTC_AC": ("WBTC", "AC", 46, 36, 10),
    "WBTC_Express": ("WBTC", "WBTC Non-AC", 52, 42, 10),
    "WBTC_NonAC": ("WBTC", "WBTC Non-AC", 68, 42, 26),
    "Private_Bus": ("Private", "Private Non-AC", 72, 40, 32),
    "Minibus": ("Minibus", "Minibus", 45, 28, 17),
}

ZONE_MAP = {
    "North": "North Kolkata (Shyambazar-Barrackpore-Airport)",
    "North-East": "North Kolkata (Shyambazar-Barrackpore-Airport)",
    "East": "Salt Lake & New Town IT Corridor",
    "South-East": "EM Bypass Corridor",
    "South": "South Kolkata (Garia-Jadavpur-Gariahat)",
    "South-West": "South Kolkata (Garia-Jadavpur-Gariahat)",
    "West_Howrah": "Howrah-Central Corridor",
    "North-West": "Howrah-Central Corridor",
}

DEFAULT_PRIORS_BY_TYPE: Dict[str, Dict[str, Any]] = {
    "AC": {
        "bus_access_class": "Standard_City_Corridor",
        "max_detour_distance_km": 3.5,
        "max_detour_time_min": 10.0,
        "max_lateral_deviation_km": 1.2,
        "max_onboard_delay_min": 7.0,
        "est_operating_cost_inr_per_km": 68,
        "equity_priority_zone": "Medium",
        "connectivity_gap_index": 0.58,
        "traffic_congestion_risk": "High",
        "uncertainty_buffer_min": 11.0,
    },
    "WBTC Non-AC": {
        "bus_access_class": "Standard_City_Corridor",
        "max_detour_distance_km": 3.5,
        "max_detour_time_min": 10.0,
        "max_lateral_deviation_km": 1.2,
        "max_onboard_delay_min": 8.0,
        "est_operating_cost_inr_per_km": 46,
        "equity_priority_zone": "Standard",
        "connectivity_gap_index": 0.55,
        "traffic_congestion_risk": "Medium",
        "uncertainty_buffer_min": 9.5,
    },
    "Private Non-AC": {
        "bus_access_class": "Standard_City_Corridor",
        "max_detour_distance_km": 3.5,
        "max_detour_time_min": 10.0,
        "max_lateral_deviation_km": 1.2,
        "max_onboard_delay_min": 8.0,
        "est_operating_cost_inr_per_km": 42,
        "equity_priority_zone": "Medium",
        "connectivity_gap_index": 0.58,
        "traffic_congestion_risk": "High",
        "uncertainty_buffer_min": 10.0,
    },
    "Minibus": {
        "bus_access_class": "Compact_Feeder_Access",
        "max_detour_distance_km": 2.5,
        "max_detour_time_min": 12.0,
        "max_lateral_deviation_km": 1.5,
        "max_onboard_delay_min": 8.0,
        "est_operating_cost_inr_per_km": 32,
        "equity_priority_zone": "Standard",
        "connectivity_gap_index": 0.52,
        "traffic_congestion_risk": "High",
        "uncertainty_buffer_min": 7.5,
    },
}


def main() -> None:
    backbone_dir = BASE_DIR / "backbone" if (BASE_DIR / "backbone").exists() else BASE_DIR
    routes_df = pd.read_csv(backbone_dir / "routes.csv")
    stops_df = pd.read_csv(backbone_dir / "stops.csv")
    route_stops_df = pd.read_csv(backbone_dir / "route_stops.csv")
    aliases_df = pd.read_csv(backbone_dir / "stop_aliases.csv")
    srp_df = pd.read_csv(BASE_DIR / "datasets" / "static_route_capacity_profiles.csv")
    new_df = pd.read_csv(NEW_CSV, encoding="utf-8-sig")

    # Build stop lookup (canonical + aliases + parenthetical stripping)
    stop_lookup: Dict[str, str] = {}
    for _, row in stops_df.iterrows():
        stop_lookup[norm_key(row["stop_name"])] = str(row["stop_id"])
    for _, row in aliases_df.iterrows():
        c = norm_key(row["stop_name"])
        a = norm_key(row["alias"])
        if c in stop_lookup:
            stop_lookup[a] = stop_lookup[c]

    def resolve_or_create_stop(
        raw_name: str,
        lat: float | None = None,
        lon: float | None = None,
    ) -> str:
        nonlocal stops_df
        nk = norm_key(raw_name)
        if nk in stop_lookup:
            sid = stop_lookup[nk]
            # Backfill missing lat/lon cleanly
            if lat is not None and lon is not None:
                mask = stops_df["stop_id"] == sid
                if stops_df.loc[mask, "lat"].isna().all():
                    stops_df.loc[mask, "lat"] = round(float(lat), 5)
                    stops_df.loc[mask, "lon"] = round(float(lon), 5)
                    stops_df.loc[mask, "coord_method"] = "newdata_backfill"
                    stops_df.loc[mask, "coord_confidence"] = "medium"
            return sid

        # Try base name without parentheses e.g. "Ballygunge Station" or "Ramlal Bazar"
        no_paren = norm_key(re.sub(r"\([^)]*\)", "", raw_name))
        if no_paren in stop_lookup:
            sid = stop_lookup[no_paren]
            stop_lookup[nk] = sid
            return sid

        # Create net-new stop cleanly
        sid = slug_id("bus", raw_name)
        existing_ids = set(stops_df["stop_id"])
        while sid in existing_ids:
            sid += "_n"

        new_stop = {
            "stop_id": sid,
            "stop_name": raw_name.strip(),
            "lat": round(float(lat), 5) if lat is not None else float("nan"),
            "lon": round(float(lon), 5) if lon is not None else float("nan"),
            "source_id": "newdata_esplanade_50",
            "notes": "Added from Esplanade 50-route dataset",
            "coord_method": "newdata_hub" if lat is not None else "",
            "coord_confidence": "medium" if lat is not None else "",
        }
        stops_df = pd.concat([stops_df, pd.DataFrame([new_stop])], ignore_index=True)
        stop_lookup[nk] = sid
        if no_paren:
            stop_lookup.setdefault(no_paren, sid)
        return sid

    # 1. Backfill any missing destination coordinates for matching stops in stops.csv
    backfilled = 0
    for _, row in new_df.iterrows():
        dst_name = str(row["destination_stop"])
        nk = norm_key(dst_name)
        sid = stop_lookup.get(nk)
        if sid:
            mask = stops_df["stop_id"] == sid
            if stops_df.loc[mask, "lat"].isna().all():
                stops_df.loc[mask, "lat"] = round(float(row["destination_lat"]), 5)
                stops_df.loc[mask, "lon"] = round(float(row["destination_lon"]), 5)
                stops_df.loc[mask, "coord_method"] = "newdata_backfill"
                stops_df.loc[mask, "coord_confidence"] = "medium"
                backfilled += 1

    # 2. Index newdata rows by upper route_code for enrichment & identify missing routes
    new_by_code = {str(r["route_code"]).strip().upper(): r for _, r in new_df.iterrows()}
    existing_codes = {str(x).strip().upper() for x in routes_df["route_name"]}
    existing_rids = set(routes_df["route_id"])

    new_route_rows = []
    new_rs_rows = []
    new_srp_rows = []

    next_srp_num = len(srp_df) + 1
    added_codes: List[str] = []

    for _, row in new_df.iterrows():
        code = str(row["route_code"]).strip()
        if code.upper() in existing_codes:
            continue

        rid = slug_id("bus", code)
        if rid in existing_rids:
            rid += "_esp"
        existing_rids.add(rid)
        existing_codes.add(code.upper())
        added_codes.append(code)

        operator, rtype, cap, seats, stand = OP_TYPE_MAP[str(row["operator_type"])]
        zone = ZONE_MAP[str(row["corridor_zone"])]
        raw_stops = [s.strip() for s in str(row["stop_sequence"]).split("|") if s.strip()]
        n_stops = len(raw_stops)

        stop_ids_seq: List[str] = []
        for idx_s, sname in enumerate(raw_stops):
            if idx_s == 0:
                sid = resolve_or_create_stop(sname, float(row["origin_lat"]), float(row["origin_lon"]))
            elif idx_s == n_stops - 1:
                sid = resolve_or_create_stop(sname, float(row["destination_lat"]), float(row["destination_lon"]))
            else:
                sid = resolve_or_create_stop(sname)
            stop_ids_seq.append(sid)

        base_dist = float(row["baseline_distance_km"])
        base_time = float(row["baseline_travel_time_min"])
        hw = int(row["headway_min"])

        new_route_rows.append(
            {
                "route_id": rid,
                "route_name": code,
                "mode": "bus",
                "operator": operator,
                "origin": raw_stops[0],
                "destination": raw_stops[-1],
                "headway_min_peak": hw,
                "headway_min_offpeak": max(hw + 6, int(round(hw * 1.4))),
                "first_service": "05:30",
                "last_service": "22:30",
                "fare_min_inr": 10 if operator != "WBTC" or rtype != "AC" else 20,
                "fare_max_inr": 45 if base_dist > 30 else 30,
                "source_id": "newdata_esplanade_50",
                "confidence": "medium",
                "notes": f"Added from newdata ({row['operator_type']}, {row['corridor_zone']})",
            }
        )

        # Build forward (direction=0) and reverse (direction=1) stop_sequence entries
        hop_count = max(1, n_stops - 1)
        for direction in (0, 1):
            seq_list = stop_ids_seq if direction == 0 else list(reversed(stop_ids_seq))
            # Partition distance smoothly using stop coordinate distances where available
            seg_weights: List[float] = []
            for k in range(len(seq_list) - 1):
                sa = stops_df.loc[stops_df["stop_id"] == seq_list[k]].iloc[0]
                sb = stops_df.loc[stops_df["stop_id"] == seq_list[k + 1]].iloc[0]
                if pd.notna(sa["lat"]) and pd.notna(sb["lat"]):
                    seg_weights.append(max(0.5, haversine_km(float(sa["lat"]), float(sa["lon"]), float(sb["lat"]), float(sb["lon"]))))
                else:
                    seg_weights.append(base_dist / hop_count)
            w_sum = sum(seg_weights) or 1.0
            hop_dists = [round(base_dist * w / w_sum, 2) for w in seg_weights]
            hop_times = [round(base_time * w / w_sum, 1) for w in seg_weights]

            cum_d = 0.0
            cum_t = 0.0
            for seq_i, sid in enumerate(seq_list, start=1):
                d_prev = 0.0 if seq_i == 1 else hop_dists[seq_i - 2]
                t_step = 0.0 if seq_i == 1 else hop_times[seq_i - 2]
                cum_d = round(cum_d + d_prev, 2)
                cum_t = round(cum_t + t_step, 1)
                new_rs_rows.append(
                    {
                        "route_id": rid,
                        "direction": direction,
                        "seq": seq_i,
                        "stop_id": sid,
                        "travel_min_from_start": cum_t,
                        "dist_km_from_prev": d_prev,
                        "dist_km_from_start": cum_d,
                        "osrm_drive_min_from_start": round(cum_t / 1.65, 1),
                        "distance_source": "origin_stop" if seq_i == 1 else "newdata_corridor_partitioned",
                    }
                )

        new_srp_rows.append(
            {
                "profile_route_id": f"SRP_{next_srp_num:04d}",
                "route_id": rid,
                "route_name": code,
                "bus_number": f"WB-04-{1100 + next_srp_num - 1}",
                "mode": "bus",
                "operator": operator,
                "route_type": rtype,
                "corridor_zone": zone,
                "route_direction": "0 (Forward)",
                "route_start_stop": raw_stops[0],
                "route_end_stop": raw_stops[-1],
                "stop_count": n_stops,
                "stop_sequence": " -> ".join(raw_stops),
                "total_capacity": cap,
                "seating_capacity": seats,
                "standing_capacity": stand,
                "schedule_profile": "Express Fixed Schedule" if "Express" in str(row["operator_type"]) else "Standard Fixed Schedule",
                "headway_min_peak": hw,
                "headway_min_offpeak": max(hw + 6, int(round(hw * 1.4))),
                "estimated_route_length_km": round(base_dist, 2),
                "estimated_route_time_min": round(base_time, 1),
            }
        )
        next_srp_num += 1

    if new_route_rows:
        routes_df = pd.concat([routes_df, pd.DataFrame(new_route_rows)], ignore_index=True)
    if new_rs_rows:
        route_stops_df = pd.concat([route_stops_df, pd.DataFrame(new_rs_rows)], ignore_index=True)
    if new_srp_rows:
        srp_df = pd.concat([srp_df, pd.DataFrame(new_srp_rows)], ignore_index=True)

    # 3. Enrich ALL rows in static_route_capacity_profiles.csv with newdata operational columns
    enrich_cols: Dict[str, List[Any]] = {
        "bus_access_class": [],
        "max_detour_distance_km": [],
        "max_detour_time_min": [],
        "max_lateral_deviation_km": [],
        "max_onboard_delay_min": [],
        "est_operating_cost_inr_per_km": [],
        "equity_priority_zone": [],
        "connectivity_gap_index": [],
        "traffic_congestion_risk": [],
        "uncertainty_buffer_min": [],
    }
    for _, r in srp_df.iterrows():
        code_u = str(r["route_name"]).strip().upper()
        rtype = str(r["route_type"])
        defaults = DEFAULT_PRIORS_BY_TYPE.get(rtype, DEFAULT_PRIORS_BY_TYPE["Private Non-AC"])
        m = new_by_code.get(code_u)
        if m is not None:
            enrich_cols["bus_access_class"].append(str(m["bus_access_class"]))
            enrich_cols["max_detour_distance_km"].append(float(m["max_detour_distance_km"]))
            enrich_cols["max_detour_time_min"].append(float(m["max_detour_time_min"]))
            enrich_cols["max_lateral_deviation_km"].append(float(m["max_lateral_deviation_km"]))
            enrich_cols["max_onboard_delay_min"].append(float(m["max_onboard_delay_min"]))
            enrich_cols["est_operating_cost_inr_per_km"].append(int(m["est_operating_cost_inr_per_km"]))
            enrich_cols["equity_priority_zone"].append(str(m["equity_priority_zone"]))
            enrich_cols["connectivity_gap_index"].append(float(m["connectivity_gap_index"]))
            enrich_cols["traffic_congestion_risk"].append(str(m["traffic_congestion_risk"]))
            enrich_cols["uncertainty_buffer_min"].append(float(m["uncertainty_buffer_min"]))
        else:
            for k, v in defaults.items():
                enrich_cols[k].append(v)

    for k, vals in enrich_cols.items():
        srp_df[k] = vals

    routes_df.to_csv(backbone_dir / "routes.csv", index=False)
    stops_df.to_csv(backbone_dir / "stops.csv", index=False)
    route_stops_df.to_csv(backbone_dir / "route_stops.csv", index=False)
    srp_df.to_csv(BASE_DIR / "datasets" / "static_route_capacity_profiles.csv", index=False)

    esp_count = route_stops_df.loc[route_stops_df["stop_id"] == "bus_esplanade", "route_id"].nunique()
    print(f"Backfilled stop coordinates: {backfilled}")
    print(f"Added {len(added_codes)} net-new routes: {added_codes}")
    print(f"Updated counts -> routes: {len(routes_df)}, esplanade_routes: {esp_count}, static_cap: {len(srp_df)}, stops: {len(stops_df)}, route_stops: {len(route_stops_df)}")


if __name__ == "__main__":
    main()
