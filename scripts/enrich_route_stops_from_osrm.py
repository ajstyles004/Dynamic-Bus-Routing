"""
Enrich `route_stops.csv` with real OpenStreetMap (OSRM) road distances and
Kolkata-calibrated bus travel times for every stop along all 605 routes
(23,688 rows across direction 0 and direction 1).

Columns in updated `route_stops.csv`:
- route_id
- direction
- seq
- stop_id
- travel_min_from_start        (cumulative bus travel time from stop 1)
- dist_km_from_prev            (real map distance from previous stop in km)
- dist_km_from_start           (cumulative real map distance from stop 1 in km)
- osrm_drive_min_from_start    (cumulative raw OSRM driving duration in min)
- distance_source              (origin_stop / osrm_map_exact / osrm_map_partitioned / ...)
"""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_PATH = Path(__file__).resolve().parent / "osrm_route_cache.json"
BUS_CONGESTION_FACTOR = 1.60
DWELL_MIN_PER_STOP = 0.4


def compute_group_metrics(
    sids: list[str],
    osrm_entry: dict | None,
    fallback_reverse_entry: dict | None = None,
) -> list[tuple[float, float, float, float, str]]:
    """
    Return per-stop list of:
    (dist_from_prev_km, dist_from_start_km, osrm_drive_min_from_start, bus_travel_min_from_start, source_tag)
    """
    n = len(sids)
    step_dists = [0.0] * n
    step_osrm_mins = [0.0] * n
    sources = ["origin_stop"] + ["terminal_corridor_estimated"] * (n - 1)

    entry = osrm_entry
    is_rev_fallback = False
    if entry is None and fallback_reverse_entry is not None:
        entry = fallback_reverse_entry
        is_rev_fallback = True

    if entry is not None and len(entry.get("geocoded_indices", [])) >= 2:
        if not is_rev_fallback:
            geo_idx = entry["geocoded_indices"]
            legs = entry["legs"]
        else:
            # Mirror direction 0 indices and reverse legs for direction 1
            orig_n = entry["stop_count"]
            geo_idx = [orig_n - 1 - idx for idx in reversed(entry["geocoded_indices"])]
            legs = list(reversed(entry["legs"]))

        total_geo_dist = sum(l["distance_km"] for l in legs)
        total_geo_hops = max(1, geo_idx[-1] - geo_idx[0])
        avg_hop_dist = max(0.35, round(total_geo_dist / total_geo_hops, 3))
        total_geo_dur = sum(l["duration_min"] for l in legs)
        avg_hop_dur = max(0.8, round(total_geo_dur / total_geo_hops, 2))

        # Fill leading un-geocoded stops (if any)
        for i in range(1, geo_idx[0] + 1):
            step_dists[i] = avg_hop_dist
            step_osrm_mins[i] = avg_hop_dur
            sources[i] = "terminal_corridor_estimated"

        # Fill exact or partitioned OSRM legs between consecutive geocoded stops
        for j in range(len(legs)):
            i_start = geo_idx[j]
            i_end = geo_idx[j + 1]
            hops = max(1, i_end - i_start)
            leg_dist = float(legs[j]["distance_km"])
            leg_dur = float(legs[j]["duration_min"])
            per_hop_d = leg_dist / hops
            per_hop_t = leg_dur / hops
            tag = (
                ("osrm_reverse_exact" if is_rev_fallback else "osrm_map_exact")
                if hops == 1
                else ("osrm_reverse_partitioned" if is_rev_fallback else "osrm_map_partitioned")
            )
            for k in range(i_start + 1, i_end + 1):
                step_dists[k] = per_hop_d
                step_osrm_mins[k] = per_hop_t
                sources[k] = tag

        # Fill trailing un-geocoded stops (if any)
        for i in range(geo_idx[-1] + 1, n):
            step_dists[i] = avg_hop_dist
            step_osrm_mins[i] = avg_hop_dur
            sources[i] = "terminal_corridor_estimated"
    else:
        for i in range(1, n):
            step_dists[i] = 0.85
            step_osrm_mins[i] = 2.0
            sources[i] = "corridor_fallback"

    results = []
    cum_dist = 0.0
    cum_osrm = 0.0
    cum_bus = 0.0
    for i in range(n):
        if i == 0:
            results.append((0.0, 0.0, 0.0, 0.0, "origin_stop"))
        else:
            d_prev = round(step_dists[i], 3)
            t_osrm_prev = step_osrm_mins[i]
            t_bus_prev = t_osrm_prev * BUS_CONGESTION_FACTOR + DWELL_MIN_PER_STOP
            cum_dist += d_prev
            cum_osrm += t_osrm_prev
            cum_bus += t_bus_prev
            results.append(
                (
                    round(d_prev, 2),
                    round(cum_dist, 2),
                    round(cum_osrm, 1),
                    round(cum_bus, 1),
                    sources[i],
                )
            )
    return results


def main() -> None:
    cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    backbone_dir = BASE_DIR / "backbone" if (BASE_DIR / "backbone").exists() else BASE_DIR
    rs = pd.read_csv(backbone_dir / "route_stops.csv")
    rs = rs[["route_id", "direction", "seq", "stop_id"]].sort_values(["route_id", "direction", "seq"]).reset_index(drop=True)

    d_prev_col = []
    d_start_col = []
    osrm_min_col = []
    bus_min_col = []
    src_col = []

    for (rid, direction), grp in rs.groupby(["route_id", "direction"], sort=False):
        sids = grp["stop_id"].tolist()
        key = f"{rid}__d{direction}"
        rev_key = f"{rid}__d0" if direction == 1 else None
        metrics = compute_group_metrics(
            sids,
            cache.get(key),
            cache.get(rev_key) if rev_key else None,
        )
        for dp, ds, om, bm, src in metrics:
            d_prev_col.append(dp)
            d_start_col.append(ds)
            osrm_min_col.append(om)
            bus_min_col.append(bm)
            src_col.append(src)

    rs["travel_min_from_start"] = bus_min_col
    rs["dist_km_from_prev"] = d_prev_col
    rs["dist_km_from_start"] = d_start_col
    rs["osrm_drive_min_from_start"] = osrm_min_col
    rs["distance_source"] = src_col

    out_path = backbone_dir / "route_stops.csv"
    rs.to_csv(out_path, index=False)
    print(f"Updated {out_path}: {len(rs)} rows x {len(rs.columns)} cols")
    print("Distance source breakdown:", rs["distance_source"].value_counts().to_dict())
    print("\nSample Bus 78 Direction 1 (Esplanade -> Barrackpore Court):")
    b78 = rs[(rs["route_id"] == "bus_78") & (rs["direction"] == 1)][
        ["seq", "stop_id", "dist_km_from_prev", "dist_km_from_start", "travel_min_from_start", "distance_source"]
    ]
    print(b78.to_string(index=False))


if __name__ == "__main__":
    main()
