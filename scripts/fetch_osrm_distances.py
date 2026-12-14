"""
Fetch real OpenStreetMap road distances and driving times via OSRM
for all Kolkata bus routes (direction 0, plus direction 1 for Esplanade routes),
and also compute real map detour distances for key Esplanade/Park St/Sealdah links.

Caches results to `scripts/osrm_route_cache.json`.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_PATH = Path(__file__).resolve().parent / "osrm_route_cache.json"


def query_osrm_route(coord_pairs: list[tuple[float, float]], retries: int = 3) -> dict | None:
    """Query OSRM route API for a sequence of (lon, lat) pairs."""
    if len(coord_pairs) < 2:
        return None
    coord_str = ";".join(f"{lon:.6f},{lat:.6f}" for lon, lat in coord_pairs)
    url = f"https://router.project-osrm.org/route/v1/driving/{coord_str}?overview=false"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "KolkataDRT-FinalYearProject/1.0"},
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if data.get("code") == "Ok" and data.get("routes"):
                r0 = data["routes"][0]
                return {
                    "total_distance_km": round(r0["distance"] / 1000.0, 3),
                    "total_duration_min": round(r0["duration"] / 60.0, 2),
                    "legs": [
                        {
                            "distance_km": round(leg["distance"] / 1000.0, 3),
                            "duration_min": round(leg["duration"] / 60.0, 2),
                        }
                        for leg in r0["legs"]
                    ],
                }
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError):
            time.sleep(0.8 * (attempt + 1))
    return None


def main() -> None:
    backbone_dir = BASE_DIR / "backbone" if (BASE_DIR / "backbone").exists() else BASE_DIR
    stops = pd.read_csv(backbone_dir / "stops.csv").set_index("stop_id")
    rs = pd.read_csv(backbone_dir / "route_stops.csv").sort_values(["route_id", "direction", "seq"])

    cache: dict[str, dict] = {}
    if CACHE_PATH.exists():
        cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))

    # Build tasks: all direction=0 routes + direction=1 for Esplanade routes
    rs0 = rs[rs["direction"] == 0]
    esplanade_routes = set(rs0.loc[rs0["stop_id"] == "bus_esplanade", "route_id"].unique())

    tasks: list[tuple[str, list[str], list[int], list[tuple[float, float]]]] = []
    for (rid, direction), grp in rs.groupby(["route_id", "direction"]):
        if direction == 1 and rid not in esplanade_routes:
            continue
        key = f"{rid}__d{direction}"
        if key in cache:
            continue
        sids = grp["stop_id"].tolist()
        geo_indices = []
        geo_coords = []
        for idx, sid in enumerate(sids):
            if sid in stops.index:
                lat = stops.loc[sid, "lat"]
                lon = stops.loc[sid, "lon"]
                if pd.notna(lat) and pd.notna(lon):
                    geo_indices.append(idx)
                    geo_coords.append((float(lon), float(lat)))
        if len(geo_coords) >= 2:
            tasks.append((key, sids, geo_indices, geo_coords))

    print(f"Cached routes: {len(cache)} | Remaining OSRM queries: {len(tasks)}")
    t0 = time.time()

    def worker(item: tuple[str, list[str], list[int], list[tuple[float, float]]]) -> tuple[str, dict | None]:
        key, sids, geo_indices, geo_coords = item
        res = query_osrm_route(geo_coords)
        if res is None:
            return key, None
        res["stop_count"] = len(sids)
        res["geocoded_indices"] = geo_indices
        return key, res

    completed = 0
    failed = 0
    if tasks:
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = {pool.submit(worker, t): t[0] for t in tasks}
            for fut in as_completed(futures):
                key, res = fut.result()
                completed += 1
                if res is not None:
                    cache[key] = res
                else:
                    failed += 1
                if completed % 100 == 0 or completed == len(tasks):
                    print(f"Progress: {completed}/{len(tasks)} (failed={failed}, elapsed={time.time()-t0:.1f}s)")
                    CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")

    # Also cache real map detour legs for Esplanade / Park Street / Sealdah / Sodepur / Belgharia
    special_pairs = [
        ("pair_esplanade_sealdah", "bus_esplanade", "bus_sealdah"),
        ("pair_sealdah_sodepur", "bus_sealdah", "bus_sodepur"),
        ("pair_esplanade_parkst", "bus_esplanade", "bus_park_street"),
        ("pair_parkst_sealdah", "bus_park_street", "bus_sealdah"),
        ("pair_sealdah_belgharia", "bus_sealdah", "bus_belgharia"),
        ("pair_belgharia_sodepur", "bus_belgharia", "bus_sodepur"),
        ("pair_esplanade_sodepur", "bus_esplanade", "bus_sodepur"),
        ("pair_esplanade_belgharia", "bus_esplanade", "bus_belgharia"),
    ]
    for pkey, s1, s2 in special_pairs:
        if pkey not in cache:
            c1 = (float(stops.loc[s1, "lon"]), float(stops.loc[s1, "lat"]))
            c2 = (float(stops.loc[s2, "lon"]), float(stops.loc[s2, "lat"]))
            res = query_osrm_route([c1, c2])
            if res:
                cache[pkey] = res

    CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")
    print(f"Saved OSRM cache ({len(cache)} entries) -> {CACHE_PATH}")


if __name__ == "__main__":
    main()
