"""
Dataset Generator for Hybrid Demand-Responsive Transit System (Kolkata Bus Routes).

Generates all 8 operational datasets specified in Section 4.2 & 4.3 of
`full_project_implementation_document.docx` and the domain workflow:
- Grounded in static Kolkata route backbone (`routes.csv`, `stops.csv`,
  `route_stops.csv`, `stop_aliases.csv`).
- Enforces realistic time-slot occupancy assumptions:
  * Office time: almost 100% occupancy (92% - 100%)
  * Normal time: very low occupancy (1% - 2% baseline, up to 5% in transitions)
- Includes explicit multi-destination office-group demand scenarios
  (e.g., 20 commuters from Park Street requesting Sealdah, Sodepur, and Belgharia
  evaluated against Route 78 Esplanade-Barrackpore and complementary routes)
- Models two-stage passenger/operator notifications and multi-bus / split-route
  operator allocation (e.g., 2 buses of Route 78, or 1 bus of Route 78 + 1 bus
  of Route 3 / AC-20).

Each generated dataset contains at least 225+ rows with full referential integrity.
"""

from __future__ import annotations

import json
import math
import random
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

SEED = 42
BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "datasets"
OSRM_CACHE_PATH = Path(__file__).resolve().parent / "osrm_route_cache.json"

TIME_SLOTS = [
    ("06:00-08:30", 6, 8, 0, "Early Morning (Normal)"),
    ("08:30-11:00", 8, 11, 1, "Morning Office Peak"),
    ("11:00-16:30", 11, 16, 0, "Midday Normal Time"),
    ("16:30-20:00", 16, 20, 1, "Evening Office Peak"),
    ("20:00-22:30", 20, 22, 0, "Late Evening Normal"),
    ("22:30-00:00", 22, 23, 0, "Night Off-Peak Normal"),
]

DAYS_OF_WEEK = [
    ("Monday", "Weekday"),
    ("Tuesday", "Weekday"),
    ("Wednesday", "Weekday"),
    ("Thursday", "Weekday"),
    ("Friday", "Weekday"),
    ("Saturday", "Weekend"),
    ("Sunday", "Weekend"),
]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two coordinates."""
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    )
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def infer_corridor_zone(text: str) -> str:
    """Assign a Kolkata corridor zone label from route name/endpoints."""
    t = text.lower()
    if any(k in t for k in ["salt", "karunamoyee", "newtown", "new town", "ecospace", "shapoorji", "sector", "technopolis"]):
        return "Salt Lake & New Town IT Corridor"
    if any(k in t for k in ["howrah", "santragachi", "nabanna", "shibpur", "bally"]):
        return "Howrah-Central Corridor"
    if any(k in t for k in ["garia", "jadavpur", "tollygunge", "behala", "joka", "thakurpukur", "baruipur", "patuli", "kamalgazi"]):
        return "South Kolkata (Garia-Jadavpur-Gariahat)"
    if any(k in t for k in ["barasat", "airport", "dum dum", "dumdum", "barrackpore", "shyambazar", "ultadanga", "madhyamgram", "sodepur", "belgharia"]):
        return "North Kolkata (Shyambazar-Barrackpore-Airport)"
    if any(k in t for k in ["ruby", "science city", "chingrighata", "bypass", "ajaynagar"]):
        return "EM Bypass Corridor"
    return "Central Kolkata (Esplanade-Park Street-Sealdah)"


def classify_route_type(row: pd.Series) -> tuple[str, int, int]:
    """Return (route_type, seating_capacity, total_capacity) from route metadata."""
    rname = str(row["route_name"]).upper()
    notes = str(row.get("notes", "")).upper()
    mode = str(row.get("mode", "bus")).lower()
    if mode == "minibus":
        return "Minibus", 28, 42
    if rname.startswith("AC") or "AC;" in notes or notes.startswith("AC"):
        return "AC", 40, 60
    if str(row.get("operator", "")).upper() == "WBTC":
        return "WBTC Non-AC", 42, 68
    return "Private Non-AC", 44, 72


def estimate_route_length_km(stop_ids: list[str], stops_map: dict) -> float:
    """Estimate route length in km using available stop coordinates."""
    coords = [
        (stops_map[s]["lat"], stops_map[s]["lon"])
        for s in stop_ids
        if s in stops_map and pd.notna(stops_map[s]["lat"]) and pd.notna(stops_map[s]["lon"])
    ]
    if len(coords) >= 2:
        dist = sum(
            haversine_km(coords[i][0], coords[i][1], coords[i + 1][0], coords[i + 1][1])
            for i in range(len(coords) - 1)
        )
        coverage_scale = len(stop_ids) / len(coords)
        return max(4.5, round(dist * 1.25 * min(coverage_scale, 1.35), 2))
    return round(max(5.0, len(stop_ids) * 0.95), 2)


def main() -> None:
    rng = random.Random(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    backbone_dir = BASE_DIR / "backbone" if (BASE_DIR / "backbone").exists() else BASE_DIR

    routes = pd.read_csv(backbone_dir / "routes.csv")
    stops = pd.read_csv(backbone_dir / "stops.csv")
    route_stops = pd.read_csv(backbone_dir / "route_stops.csv")
    aliases = pd.read_csv(backbone_dir / "stop_aliases.csv")

    stops_map = stops.set_index("stop_id").to_dict("index")
    stop_name_to_id = {
        str(r["stop_name"]).strip().lower(): r["stop_id"]
        for _, r in stops.iterrows()
    }

    canonical_to_aliases: dict[str, list[str]] = {}
    for _, row in aliases.iterrows():
        cname = str(row["stop_name"]).strip().lower()
        al = str(row["alias"]).strip()
        if cname in stop_name_to_id:
            sid = stop_name_to_id[cname]
            canonical_to_aliases.setdefault(sid, []).append(al)

    osrm_cache = (
        json.loads(OSRM_CACHE_PATH.read_text(encoding="utf-8"))
        if OSRM_CACHE_PATH.exists()
        else {}
    )

    rs_sorted = route_stops.sort_values(["route_id", "direction", "seq"])
    route_stop_lists: dict[str, list[str]] = {
        rid: grp["stop_id"].tolist()
        for rid, grp in rs_sorted[rs_sorted["direction"] == 0].groupby("route_id")
    }
    route_stop_lists_dir1: dict[str, list[str]] = {
        rid: grp["stop_id"].tolist()
        for rid, grp in rs_sorted[rs_sorted["direction"] == 1].groupby("route_id")
    }

    # Build lookup of real map totals from enriched route_stops.csv
    route_dir_totals: dict[tuple[str, int], tuple[float, float]] = {}
    if "dist_km_from_start" in rs_sorted.columns:
        for (rid, d), grp in rs_sorted.groupby(["route_id", "direction"]):
            route_dir_totals[(rid, int(d))] = (
                round(float(grp["dist_km_from_start"].iloc[-1]), 2),
                round(float(grp["travel_min_from_start"].iloc[-1]), 1),
            )

    # ------------------------------------------------------------------
    # 0. Stop-to-Stop Segment Dataset (real OSRM map segments from route_stops.csv)
    # ------------------------------------------------------------------
    esplanade_all = [r for r in route_stop_lists if "bus_esplanade" in route_stop_lists[r]]
    seg_routes = list(dict.fromkeys(
        ["bus_78", "bus_ac20", "bus_3", "bus_c36"] + esplanade_all[:45]
    ))
    seg_rows = []
    seg_counter = 1
    rs0_by_route = {rid: grp.reset_index(drop=True) for rid, grp in rs_sorted[rs_sorted["direction"] == 0].groupby("route_id")}
    for rid in seg_routes:
        grp = rs0_by_route.get(rid)
        if grp is None:
            continue
        for i in range(len(grp) - 1):
            row_from = grp.iloc[i]
            row_to = grp.iloc[i + 1]
            s_from, s_to = row_from["stop_id"], row_to["stop_id"]
            info_from = stops_map.get(s_from, {})
            info_to = stops_map.get(s_to, {})
            if "dist_km_from_prev" in grp.columns:
                seg_dist = round(float(row_to["dist_km_from_prev"]), 2)
                seg_time = round(float(row_to["travel_min_from_start"]) - float(row_from["travel_min_from_start"]), 1)
                c_src = str(row_to["distance_source"])
            else:
                seg_dist = 0.85
                seg_time = 3.1
                c_src = "corridor_estimated"
            seg_rows.append(
                {
                    "segment_id": f"SEG_{seg_counter:05d}",
                    "route_id": rid,
                    "direction": 0,
                    "seq_from": int(row_from["seq"]),
                    "seq_to": int(row_to["seq"]),
                    "from_stop_id": s_from,
                    "from_stop_name": info_from.get("stop_name", s_from),
                    "to_stop_id": s_to,
                    "to_stop_name": info_to.get("stop_name", s_to),
                    "segment_distance_km": seg_dist,
                    "segment_travel_time_min": max(0.5, seg_time),
                    "distance_source": c_src,
                }
            )
            seg_counter += 1
    seg_df = pd.DataFrame(seg_rows)

    # ------------------------------------------------------------------
    # 1. Static Route and Capacity Profile (all 605 routes, using OSRM route totals)
    # ------------------------------------------------------------------
    static_rows = []
    for idx, r in routes.iterrows():
        rid = r["route_id"]
        sids = route_stop_lists.get(rid, [])
        rtype, seat_cap, tot_cap = classify_route_type(r)
        start_stop = stops_map[sids[0]]["stop_name"] if sids else r["origin"]
        end_stop = stops_map[sids[-1]]["stop_name"] if sids else r["destination"]
        stop_names_seq = " -> ".join(stops_map[s]["stop_name"] for s in sids if s in stops_map)
        if (rid, 0) in route_dir_totals:
            length_km, time_min = route_dir_totals[(rid, 0)]
        else:
            length_km = estimate_route_length_km(sids, stops_map)
            avg_speed_kmh = 20.5 if rtype == "AC" else (18.5 if rtype == "Minibus" else 19.0)
            time_min = round((length_km / avg_speed_kmh) * 60 + len(sids) * 0.4, 1)
        headway_peak = 10 if rtype == "AC" else (8 if rtype == "Private Non-AC" else 12)
        headway_offpeak = headway_peak + 8
        zone = infer_corridor_zone(f"{r['origin']} {r['destination']} {stop_names_seq}")

        static_rows.append(
            {
                "profile_route_id": f"SRP_{idx + 1:04d}",
                "route_id": rid,
                "route_name": r["route_name"],
                "bus_number": f"WB-04-{1100 + idx}",
                "mode": r["mode"],
                "operator": r["operator"] if pd.notna(r["operator"]) else "private",
                "route_type": rtype,
                "corridor_zone": zone,
                "route_direction": "0 (Forward)",
                "route_start_stop": start_stop,
                "route_end_stop": end_stop,
                "stop_count": len(sids),
                "stop_sequence": stop_names_seq,
                "total_capacity": tot_cap,
                "seating_capacity": seat_cap,
                "standing_capacity": tot_cap - seat_cap,
                "schedule_profile": "High-Frequency Office + Standard Off-Peak" if headway_peak <= 10 else "Standard Fixed Schedule",
                "headway_min_peak": headway_peak,
                "headway_min_offpeak": headway_offpeak,
                "estimated_route_length_km": length_km,
                "estimated_route_time_min": time_min,
            }
        )
    static_df = pd.DataFrame(static_rows)
    static_map = static_df.set_index("route_id").to_dict("index")

    candidate_routes = []
    for rid, sids in route_stop_lists.items():
        if len(sids) < 6:
            continue
        with_c = sum(1 for s in sids if s in stops_map and pd.notna(stops_map[s]["lat"]) and pd.notna(stops_map[s]["lon"]))
        if with_c / len(sids) >= 0.70:
            candidate_routes.append(rid)
    candidate_routes.sort()

    # Prioritize Esplanade-serving routes (main focus area: bus_esplanade)
    esplanade_routes = [r for r in candidate_routes if "bus_esplanade" in route_stop_lists.get(r, [])]
    preferred_ids = [
        "bus_78", "bus_ac20", "bus_3", "bus_c36",
        "bus_ac1", "bus_ac2", "bus_ac4", "bus_ac5", "bus_ac6", "bus_ac12",
        "bus_ac12d", "bus_ac24", "bus_ac24a", "bus_s5", "bus_s9c", "bus_s37a",
        "bus_12c_1", "bus_12", "bus_13", "bus_80b",
    ]
    featured_routes = [r for r in preferred_ids if r in static_map]
    for r in esplanade_routes + candidate_routes:
        if len(featured_routes) >= 40:
            break
        if r not in featured_routes:
            featured_routes.append(r)

    # ------------------------------------------------------------------
    # 2. Occupancy Profile Dataset (20 routes * 6 time slots * 2 day types = 240 rows)
    #    Office time: ~100% (92% - 99%)
    #    Normal time: ~1-2% (1% - 5%, with 1-2% in midday/night normal slots)
    # ------------------------------------------------------------------
    occ_rows = []
    occ_lookup: dict[tuple[str, str, str], dict] = {}
    p_idx = 1
    for rid in featured_routes:
        rinfo = static_map[rid]
        for slot, _, _, office_flag, slot_label in TIME_SLOTS:
            for day_type in ["Weekday", "Weekend"]:
                if day_type == "Weekday" and office_flag == 1:
                    occ_pct = rng.randint(93, 99)
                    occ_label = "Almost Full (~100% Office Peak)"
                    is_office = 1
                    is_normal = 0
                elif day_type == "Weekday" and slot in ("11:00-16:30", "22:30-00:00"):
                    occ_pct = rng.choice([1, 2, 2, 3])
                    occ_label = "Very Low (1-2% Normal Time)"
                    is_office = 0
                    is_normal = 1
                elif day_type == "Weekday":
                    occ_pct = rng.randint(2, 6)
                    occ_label = "Very Low (Normal Time)"
                    is_office = 0
                    is_normal = 1
                else:
                    if slot in ("11:00-16:30", "16:30-20:00"):
                        occ_pct = rng.randint(8, 22)
                        occ_label = "Low (Weekend Normal)"
                    else:
                        occ_pct = rng.choice([1, 2, 2, 4])
                        occ_label = "Very Low (1-2% Weekend Off-Peak)"
                    is_office = 0
                    is_normal = 1

                avail_factor = round(max(0.01, 1.0 - occ_pct / 100.0), 2)
                row_dict = {
                    "profile_id": f"OCC_{p_idx:04d}",
                    "route_id": rid,
                    "route_name": rinfo["route_name"],
                    "route_type": rinfo["route_type"],
                    "corridor_zone": rinfo["corridor_zone"],
                    "time_slot": slot,
                    "slot_description": slot_label,
                    "day_type": day_type,
                    "occupancy_profile": occ_label,
                    "expected_occupancy_percent": occ_pct,
                    "office_time_flag": is_office,
                    "normal_time_flag": is_normal,
                    "available_capacity_factor": avail_factor,
                }
                occ_rows.append(row_dict)
                occ_lookup[(rid, slot, day_type)] = row_dict
                p_idx += 1
    occ_df = pd.DataFrame(occ_rows)

    def get_occupancy(rid: str, slot: str, day_type: str) -> tuple[int, str]:
        if (rid, slot, day_type) in occ_lookup:
            rec = occ_lookup[(rid, slot, day_type)]
            return int(rec["expected_occupancy_percent"]), str(rec["occupancy_profile"])
        office_flag = next(o for s, _, _, o, _ in TIME_SLOTS if s == slot)
        if day_type == "Weekday" and office_flag == 1:
            return rng.randint(93, 99), "Almost Full (~100% Office Peak)"
        if day_type == "Weekend":
            return rng.randint(2, 18), "Low (Weekend Normal)"
        return rng.choice([1, 2, 2, 4]), "Very Low (1-2% Normal Time)"

    stop_to_routes: dict[str, list[tuple[str, int]]] = {}
    for rid in candidate_routes:
        for seq_i, sid in enumerate(route_stop_lists[rid]):
            stop_to_routes.setdefault(sid, []).append((rid, seq_i))

    # ------------------------------------------------------------------
    # 3. Generate Demand Clusters + Passenger Requests
    #    Centered on main focus area: Esplanade Bus Stop (bus_esplanade),
    #    including explicit Route 78 multi-destination office-group scenarios
    #    (Normal Time 1-2% vs Office Time ~100% occupancy).
    # ------------------------------------------------------------------
    pool_routes = featured_routes + esplanade_routes[:45] + candidate_routes[:20]
    pool_routes = list(dict.fromkeys(pool_routes))

    req_rows = []
    cluster_rows = []
    seen_req_signatures: set[tuple[str, str, str]] = set()
    req_counter = 1
    base_date = datetime(2026, 10, 5)

    # Explicit Flagship Scenarios anchored at main focus area: Esplanade (and Park St feeder)
    flagship_scenarios = [
        {
            "desc": "Esplanade Normal Time 20-person office batch -> Sealdah/Sodepur/Belgharia (1x Route 78 + 1x Route 3)",
            "src_sid": "bus_esplanade",
            "legs": [
                ("bus_sealdah", 6),
                ("bus_sodepur", 8),
                ("bus_belgharia", 6),
            ],
            "primary_dst_sid": "bus_sodepur",
            "slot": "11:00-16:30",
            "h_start": 14,
            "day_offset": 1,  # Tuesday
            "is_office": 0,
            "seed_route": "bus_78",
            "alt_route": "bus_3",
            "pref_time": "14:15",
            "multi_bus_hint": "1 bus of Route 78 + 1 bus of Route 3",
        },
        {
            "desc": "Esplanade Normal Time 20-person office batch -> Sodepur/Belgharia/Sealdah (2x Route 78)",
            "src_sid": "bus_esplanade",
            "legs": [
                ("bus_sodepur", 9),
                ("bus_belgharia", 7),
                ("bus_sealdah", 4),
            ],
            "primary_dst_sid": "bus_sodepur",
            "slot": "11:00-16:30",
            "h_start": 15,
            "day_offset": 2,  # Wednesday
            "is_office": 0,
            "seed_route": "bus_78",
            "alt_route": "bus_ac20",
            "pref_time": "15:10",
            "multi_bus_hint": "2 buses of Route 78",
        },
        {
            "desc": "Esplanade Office Time 20-person office batch -> Sealdah/Sodepur/Belgharia (~100% occupancy)",
            "src_sid": "bus_esplanade",
            "legs": [
                ("bus_sealdah", 6),
                ("bus_sodepur", 8),
                ("bus_belgharia", 6),
            ],
            "primary_dst_sid": "bus_sodepur",
            "slot": "16:30-20:00",
            "h_start": 18,
            "day_offset": 3,  # Thursday
            "is_office": 1,
            "seed_route": "bus_78",
            "alt_route": "bus_ac20",
            "pref_time": "18:15",
            "multi_bus_hint": "Rejected or requires spare reserve dispatch",
        },
        {
            "desc": "Park Street (Esplanade feeder) Normal Time 20-person office batch -> Sodepur/Belgharia/Sealdah (2x Route 78)",
            "src_sid": "bus_park_street",
            "legs": [
                ("bus_sealdah", 6),
                ("bus_sodepur", 8),
                ("bus_belgharia", 6),
            ],
            "primary_dst_sid": "bus_sodepur",
            "slot": "11:00-16:30",
            "h_start": 14,
            "day_offset": 4,  # Friday
            "is_office": 0,
            "seed_route": "bus_78",
            "alt_route": "bus_ac20",
            "pref_time": "14:45",
            "multi_bus_hint": "2 buses of Route 78",
        },
    ]

    for idx_sc, sc in enumerate(flagship_scenarios, start=1):
        cid = f"CLU_{idx_sc:04d}"
        src_sid = sc["src_sid"]
        src_name = stops_map[src_sid]["stop_name"]
        day_name, day_type = DAYS_OF_WEEK[sc["day_offset"]]
        total_pax = sum(p for _, p in sc["legs"])
        breakdown_parts = []
        for dst_sid, leg_pax in sc["legs"]:
            dname = stops_map[dst_sid]["stop_name"]
            breakdown_parts.append(f"{dname} ({leg_pax})")
            req_dt = base_date + timedelta(days=sc["day_offset"], hours=sc["h_start"], minutes=5)
            while (src_name, dname, req_dt.strftime("%Y-%m-%d %H:%M")) in seen_req_signatures:
                req_dt += timedelta(minutes=1)
            seen_req_signatures.add((src_name, dname, req_dt.strftime("%Y-%m-%d %H:%M")))
            req_rows.append(
                {
                    "request_id": f"REQ_{req_counter:05d}",
                    "source_stop": src_name,
                    "source_stop_id": src_sid,
                    "destination_stop": dname,
                    "destination_stop_id": dst_sid,
                    "number_of_passengers": leg_pax,
                    "request_time": req_dt.strftime("%Y-%m-%d %H:%M"),
                    "preferred_detour_time": sc["pref_time"],
                    "requested_time_period": "Office Time" if sc["is_office"] else "Normal Time",
                    "time_window": sc["slot"],
                    "trip_type": "Office Group Demand",
                    "office_time_flag": sc["is_office"],
                    "day_of_week": day_name,
                    "day_type": day_type,
                    "request_status": "sent_to_operator",
                    "cluster_id": cid,
                }
            )
            req_counter += 1

        cluster_rows.append(
            {
                "cluster_id": cid,
                "source_area": src_name,
                "source_stop_id": src_sid,
                "destination_area": stops_map[sc["primary_dst_sid"]]["stop_name"],
                "destination_stop_id": sc["primary_dst_sid"],
                "destination_breakdown": "; ".join(breakdown_parts),
                "total_passengers": total_pax,
                "request_count": len(sc["legs"]),
                "cluster_time_window": sc["slot"],
                "preferred_detour_time": sc["pref_time"],
                "requested_time_period": "Office Time" if sc["is_office"] else "Normal Time",
                "day_type": day_type,
                "office_time_flag": sc["is_office"],
                "historical_demand_freq": 88 if sc["is_office"] else 62,
                "demand_score": 0.96 if sc["is_office"] else 0.84,
                "priority_label": "High",
                "cluster_status": "Evaluated",
                "_seed_route_id": sc["seed_route"],
                "_alt_route_id": sc["alt_route"],
                "_multi_hint": sc["multi_bus_hint"],
            }
        )

    target_clusters = 450
    for c_idx in range(len(flagship_scenarios) + 1, target_clusters + 1):
        cid = f"CLU_{c_idx:04d}"
        primary_rid = rng.choice(pool_routes)
        # Pick direction 0 or direction 1 so Esplanade works naturally as origin or destination
        use_dir1 = rng.random() < 0.45 and primary_rid in route_stop_lists_dir1
        sids = route_stop_lists_dir1[primary_rid] if use_dir1 else route_stop_lists[primary_rid]
        coord_indices = [
            i for i, s in enumerate(sids)
            if pd.notna(stops_map[s]["lat"]) and pd.notna(stops_map[s]["lon"])
        ]
        if len(coord_indices) < 2:
            coord_indices = list(range(len(sids)))

        is_reverse_edge = rng.random() < 0.12
        # Bias toward Esplanade when present on the route
        if "bus_esplanade" in sids and not is_reverse_edge and rng.random() < 0.60:
            esp_i = sids.index("bus_esplanade")
            later = [i for i in coord_indices if i > esp_i]
            earlier = [i for i in coord_indices if i < esp_i]
            if later:
                src_idx = esp_i
                dst_idx = rng.choice(later)
            elif earlier:
                src_idx = rng.choice(earlier)
                dst_idx = esp_i
            else:
                src_idx, dst_idx = sorted(rng.sample(coord_indices, 2))
        else:
            i1, i2 = sorted(rng.sample(coord_indices, 2))
            src_idx, dst_idx = (i2, i1) if is_reverse_edge else (i1, i2)

        src_sid = sids[src_idx]
        dst_sid = sids[dst_idx]
        src_name_canon = stops_map[src_sid]["stop_name"]
        dst_name_canon = stops_map[dst_sid]["stop_name"]

        day_offset = rng.choices(range(7), weights=[18, 18, 18, 18, 16, 7, 5])[0]
        day_name, day_type = DAYS_OF_WEEK[day_offset]
        slot_weights = [8, 26, 24, 26, 12, 4] if day_type == "Weekday" else [6, 14, 34, 30, 12, 4]
        slot, h_start, h_end, slot_office, _ = rng.choices(TIME_SLOTS, weights=slot_weights)[0]
        is_office = 1 if (day_type == "Weekday" and slot_office == 1) else 0

        # Group 1 to 4 requests (some large office groups 5-18 pax)
        n_reqs = rng.choices([1, 2, 3, 4], weights=[22, 42, 26, 10])[0]
        cluster_pax = 0
        sub_dests: dict[str, int] = {}
        pref_time_str = f"{rng.randint(h_start, max(h_start, h_end - 1)):02d}:{rng.choice(['00', '15', '30', '45'])}"

        for _ in range(n_reqs):
            src_display = (
                rng.choice(canonical_to_aliases[src_sid])
                if src_sid in canonical_to_aliases and rng.random() < 0.30
                else src_name_canon
            )
            # Pick primary destination or an adjacent downstream stop on the same corridor
            if not is_reverse_edge and dst_idx + 1 < len(sids) and rng.random() < 0.25:
                sub_dst_sid = sids[dst_idx + 1]
            else:
                sub_dst_sid = dst_sid
            sub_dst_canon = stops_map[sub_dst_sid]["stop_name"]
            dst_display = (
                rng.choice(canonical_to_aliases[sub_dst_sid])
                if sub_dst_sid in canonical_to_aliases and rng.random() < 0.30
                else sub_dst_canon
            )

            pax = (
                rng.choices([1, 2, 4, 6, 8], weights=[32, 26, 20, 14, 8])[0]
                if is_office
                else rng.choices([1, 2, 3, 5], weights=[48, 28, 16, 8])[0]
            )
            cluster_pax += pax
            sub_dests[sub_dst_canon] = sub_dests.get(sub_dst_canon, 0) + pax

            req_dt = base_date + timedelta(
                days=day_offset + rng.randint(0, 5) * 7,
                hours=rng.randint(h_start, max(h_start, h_end - 1)),
                minutes=rng.randint(0, 59),
            )
            while (src_sid, sub_dst_sid, req_dt.strftime("%Y-%m-%d %H:%M")) in seen_req_signatures:
                req_dt += timedelta(minutes=1)
            seen_req_signatures.add((src_sid, sub_dst_sid, req_dt.strftime("%Y-%m-%d %H:%M")))
            trip_type = (
                rng.choice(["Office Commute", "Corporate Group", "Institutional"])
                if is_office
                else rng.choice(["Shopping / Personal", "Medical", "Standard Commute", "Leisure"])
            )

            req_rows.append(
                {
                    "request_id": f"REQ_{req_counter:05d}",
                    "source_stop": src_display,
                    "source_stop_id": src_sid,
                    "destination_stop": dst_display,
                    "destination_stop_id": sub_dst_sid,
                    "number_of_passengers": pax,
                    "request_time": req_dt.strftime("%Y-%m-%d %H:%M"),
                    "preferred_detour_time": pref_time_str,
                    "requested_time_period": "Office Time" if is_office else "Normal Time",
                    "time_window": slot,
                    "trip_type": trip_type,
                    "office_time_flag": is_office,
                    "day_of_week": day_name,
                    "day_type": day_type,
                    "request_status": "sent_to_operator",
                    "cluster_id": cid,
                }
            )
            req_counter += 1

        hist_freq = rng.randint(18, 95) if is_office else rng.randint(5, 55)
        pax_norm = min(1.0, cluster_pax / 18.0)
        req_norm = min(1.0, n_reqs / 4.0)
        hist_norm = min(1.0, hist_freq / 100.0)
        demand_score = round(
            min(0.99, max(0.15, 0.35 * pax_norm + 0.20 * req_norm + 0.25 * is_office + 0.20 * hist_norm)),
            3,
        )
        priority = "High" if demand_score >= 0.65 else ("Medium" if demand_score >= 0.40 else "Low")
        breakdown_str = "; ".join(f"{k} ({v})" for k, v in sub_dests.items())

        cluster_rows.append(
            {
                "cluster_id": cid,
                "source_area": src_name_canon,
                "source_stop_id": src_sid,
                "destination_area": dst_name_canon,
                "destination_stop_id": dst_sid,
                "destination_breakdown": breakdown_str,
                "total_passengers": cluster_pax,
                "request_count": n_reqs,
                "cluster_time_window": slot,
                "preferred_detour_time": pref_time_str,
                "requested_time_period": "Office Time" if is_office else "Normal Time",
                "day_type": day_type,
                "office_time_flag": is_office,
                "historical_demand_freq": hist_freq,
                "demand_score": demand_score,
                "priority_label": priority,
                "cluster_status": "Evaluated",
                "_seed_route_id": primary_rid,
                "_alt_route_id": "",
                "_multi_hint": "",
            }
        )

    # Add 22 unclustered live-arrival / rejected validation test cases
    invalid_stops = ["Unknown Sector X", "Invalid Stop 99", "Closed Terminus", "Test Hub A"]
    for j in range(22):
        is_invalid = j < 10
        rid_tmp = rng.choice(pool_routes)
        sids = route_stop_lists[rid_tmp]
        s1, s2 = rng.sample(sids, 2)
        slot, h_start, h_end, slot_office, _ = rng.choice(TIME_SLOTS)
        day_offset = rng.randint(0, 6)
        day_name, day_type = DAYS_OF_WEEK[day_offset]
        is_office = 1 if (day_type == "Weekday" and slot_office == 1) else 0
        req_dt = base_date + timedelta(days=42 + day_offset, hours=h_start, minutes=rng.randint(0, 59))
        pref_dt = req_dt + timedelta(minutes=15)

        if is_invalid:
            src_disp = rng.choice(invalid_stops) if j % 2 == 0 else stops_map[s1]["stop_name"]
            dst_disp = stops_map[s2]["stop_name"] if j % 2 == 0 else rng.choice(invalid_stops)
            src_sid_val = "" if j % 2 == 0 else s1
            dst_sid_val = s2 if j % 2 == 0 else ""
            pax = 0 if j in (1, 7) else rng.randint(1, 3)
            status = "rejected"
        else:
            src_disp = stops_map[s1]["stop_name"]
            dst_disp = stops_map[s2]["stop_name"]
            src_sid_val = s1
            dst_sid_val = s2
            pax = rng.randint(1, 4)
            status = "pending"

        while (src_disp, dst_disp, req_dt.strftime("%Y-%m-%d %H:%M")) in seen_req_signatures:
            req_dt += timedelta(minutes=1)
        seen_req_signatures.add((src_disp, dst_disp, req_dt.strftime("%Y-%m-%d %H:%M")))

        req_rows.append(
            {
                "request_id": f"REQ_{req_counter:05d}",
                "source_stop": src_disp,
                "source_stop_id": src_sid_val,
                "destination_stop": dst_disp,
                "destination_stop_id": dst_sid_val,
                "number_of_passengers": pax,
                "request_time": req_dt.strftime("%Y-%m-%d %H:%M"),
                "preferred_detour_time": pref_dt.strftime("%H:%M"),
                "requested_time_period": "Office Time" if is_office else "Normal Time",
                "time_window": slot,
                "trip_type": "Standard Commute",
                "office_time_flag": is_office,
                "day_of_week": day_name,
                "day_type": day_type,
                "request_status": status,
                "cluster_id": "",
            }
        )
        req_counter += 1

    req_df = pd.DataFrame(req_rows)

    # ------------------------------------------------------------------
    # 4. Feasibility Output, 5. Detour Cost, 6. Operator Decisions
    # ------------------------------------------------------------------
    feas_rows = []
    detour_rows = []
    decision_rows = []

    f_counter = 1
    d_counter = 1
    op_counter = 1

    for c_pos, clu in enumerate(cluster_rows):
        cid = clu["cluster_id"]
        src_sid = clu["source_stop_id"]
        dst_sid = clu["destination_stop_id"]
        slot = clu["cluster_time_window"]
        day_type = clu["day_type"]
        pax = clu["total_passengers"]
        d_score = clu["demand_score"]
        is_flagship = c_pos < len(flagship_scenarios)

        src_candidates = [rid for rid, _ in stop_to_routes.get(src_sid, [])]
        dst_set = {rid for rid, _ in stop_to_routes.get(dst_sid, [])}
        both_candidates = [r for r in src_candidates if r in dst_set]

        chosen_candidates = [clu["_seed_route_id"]]
        if clu["_alt_route_id"] and clu["_alt_route_id"] not in chosen_candidates:
            chosen_candidates.append(clu["_alt_route_id"])
        for r in both_candidates + src_candidates:
            if r not in chosen_candidates:
                chosen_candidates.append(r)
            if len(chosen_candidates) >= 2:
                break

        if not is_flagship and len(chosen_candidates) > 1 and rng.random() > 0.62:
            chosen_candidates = chosen_candidates[:1]

        cluster_feas_candidates = []

        for rid in chosen_candidates:
            sids_d0 = route_stop_lists[rid]
            sids_d1 = route_stop_lists_dir1.get(rid, list(reversed(sids_d0)))
            rinfo = static_map[rid]
            tot_cap = int(rinfo["total_capacity"])
            orig_len = float(rinfo["estimated_route_length_km"])
            orig_time = float(rinfo["estimated_route_time_min"])
            eval_dir = 0

            if is_flagship and rid == "bus_78":
                # Use real OSRM route totals for bus_78 dir 1 (Esplanade -> Barrackpore Court)
                orig_len, orig_time = route_dir_totals.get(("bus_78", 1), (orig_len, orig_time))
                has_src, has_dst = True, True
                order_ok = True
                route_compat = 1
                eval_dir = 1
                if src_sid == "bus_esplanade":
                    # Real OSRM map detour: (Esplanade->Sealdah 2.85 + Sealdah->Sodepur 16.04) - (Esplanade->Sodepur 16.33)
                    d_es = osrm_cache.get("pair_esplanade_sealdah", {}).get("total_distance_km", 2.85)
                    d_ss = osrm_cache.get("pair_sealdah_sodepur", {}).get("total_distance_km", 16.04)
                    d_direct = osrm_cache.get("pair_esplanade_sodepur", {}).get("total_distance_km", 16.33)
                    extra_dist = round(max(0.5, d_es + d_ss - d_direct), 2)
                    added_stops = 1
                else:
                    # Park Street feeder detour from Esplanade (2 * pair_esplanade_parkst = 2.62 km)
                    d_ep = osrm_cache.get("pair_esplanade_parkst", {}).get("total_distance_km", 1.31)
                    extra_dist = round(2.0 * d_ep, 2)
                    added_stops = 2
            else:
                has_src = src_sid in sids_d0
                has_dst = dst_sid in sids_d0
                if has_src and has_dst:
                    if sids_d0.index(src_sid) < sids_d0.index(dst_sid):
                        order_ok = True
                        eval_dir = 0
                    elif src_sid in sids_d1 and dst_sid in sids_d1 and sids_d1.index(src_sid) < sids_d1.index(dst_sid):
                        order_ok = True
                        eval_dir = 1
                    else:
                        order_ok = False
                    route_compat = 1
                elif has_src or has_dst:
                    order_ok = True
                    route_compat = 1
                else:
                    order_ok = False
                    route_compat = 0

                if has_src and has_dst and order_ok:
                    added_stops = rng.choice([0, 1])
                    extra_dist = round(rng.uniform(0.3, 1.5), 2) if added_stops else 0.0
                elif has_src or has_dst:
                    added_stops = rng.randint(1, 3)
                    extra_dist = round(rng.uniform(1.4, 3.6), 2)
                else:
                    added_stops = rng.randint(3, 5)
                    extra_dist = round(rng.uniform(4.2, 6.8), 2)
                if not order_ok and has_src and has_dst:
                    added_stops = rng.randint(2, 4)
                    extra_dist = round(rng.uniform(3.5, 6.2), 2)

            occ_pct, _ = get_occupancy(rid, slot, day_type)
            avail_seats_single_bus = max(0, int(round(tot_cap * (1.0 - occ_pct / 100.0))))
            # In normal time (~1-2% occupied), a single bus has ~66-70 seats available!
            # In office time (~95-99% occupied), a single bus only has 1-4 seats available.
            cap_fit = 1 if avail_seats_single_bus >= pax else 0
            buses_needed = (
                max(1, math.ceil(pax / max(1, avail_seats_single_bus)))
                if avail_seats_single_bus > 0
                else max(1, math.ceil(pax / 15))
            )
            if is_flagship and clu["office_time_flag"] == 0:
                buses_needed = 2  # Multi-destination split (Park Street->Sealdah + Park Street->Sodepur/Belgharia)

            time_fit = 1 if (clu["office_time_flag"] == 0 or d_score >= 0.50) else 0
            occ_fit = round(max(0.01, 1.0 - occ_pct / 100.0), 3)
            extra_time = round(extra_dist * 3.0 + added_stops * 1.2, 1)
            wait_time = round(rng.uniform(4.0, float(rinfo["headway_min_peak"]) + 4.0), 1)

            feas_score = round(
                0.30 * route_compat
                + 0.25 * cap_fit
                + 0.15 * time_fit
                + 0.15 * occ_fit
                + 0.15 * d_score,
                3,
            )

            hard_pass = bool(route_compat == 1 and order_ok and cap_fit == 1 and extra_dist <= 4.5)
            is_feasible = hard_pass and feas_score >= 0.62

            r_label = rinfo["route_name"]
            if is_feasible:
                acc_reason = (
                    f"{clu['requested_time_period']} ({occ_pct}% occupied, {avail_seats_single_bus} seats free); "
                    f"stop order valid; detour +{extra_dist} km / +{extra_time} min"
                )
                rej_reason = ""
                notif1 = f"The route is feasible to detour and bus No. {r_label} has been contacted based on demand."
            else:
                reasons = []
                if not order_ok:
                    reasons.append("Reverse stop order violates route direction")
                if route_compat == 0:
                    reasons.append("Stops outside supported corridor")
                if cap_fit == 0:
                    reasons.append(
                        f"{clu['requested_time_period']} occupancy near full ({occ_pct}% occupied, only {avail_seats_single_bus} seats free for {pax} pax)"
                    )
                if extra_dist > 4.5:
                    reasons.append(f"Excessive detour distance ({extra_dist} km)")
                if not reasons:
                    reasons.append(f"Feasibility score {feas_score} below threshold 0.62")
                acc_reason = ""
                rej_reason = "; ".join(reasons)
                notif1 = f"Route {r_label} cannot absorb {pax} pax on regular service ({occ_pct}% occupied); escalated to operator for reserve check."

            fid = f"FEA_{f_counter:04d}"
            f_counter += 1

            feas_rec = {
                "feasibility_id": fid,
                "cluster_id": cid,
                "route_id": rid,
                "route_name": r_label,
                "direction": eval_dir,
                "route_compatible": route_compat,
                "stop_order_valid": int(order_ok),
                "expected_occupancy_percent": occ_pct,
                "available_seats_estimate": avail_seats_single_bus,
                "buses_needed_estimate": min(buses_needed, 3),
                "capacity_fit": cap_fit,
                "time_fit": time_fit,
                "occupancy_fit": occ_fit,
                "feasibility_score": feas_score,
                "feasible_or_not": "Feasible" if is_feasible else "Not Feasible",
                "acceptance_reason": acc_reason,
                "rejection_reason": rej_reason,
                "estimated_wait_time_min": wait_time,
                "estimated_detour_distance_km": extra_dist,
                "estimated_detour_time_min": extra_time,
                "notification_stage_1": notif1,
            }
            feas_rows.append(feas_rec)
            cluster_feas_candidates.append(feas_rec)

            occ_penalty = round((occ_pct / 100.0) * 1.5, 3)
            delay_penalty = round((extra_time / max(1.0, orig_time)) * 10.0, 3)
            detour_cost = round(
                0.35 * extra_dist + 0.25 * extra_time + 0.20 * occ_penalty + 0.20 * delay_penalty,
                3,
            )
            impact_lvl = "Low" if detour_cost <= 2.2 else ("Moderate" if detour_cost <= 4.5 else "High")

            detour_rows.append(
                {
                    "detour_id": f"DET_{d_counter:04d}",
                    "feasibility_id": fid,
                    "cluster_id": cid,
                    "route_id": rid,
                    "original_route_length_km": orig_len,
                    "modified_route_length_km": round(orig_len + extra_dist, 2),
                    "original_route_time_min": orig_time,
                    "modified_route_time_min": round(orig_time + extra_time, 1),
                    "added_stops_count": added_stops,
                    "extra_distance_km": extra_dist,
                    "extra_time_min": extra_time,
                    "occupancy_penalty": occ_penalty,
                    "delay_penalty": delay_penalty,
                    "detour_cost_score": detour_cost,
                    "impact_level": impact_lvl,
                }
            )
            d_counter += 1

        # Select top-ranked candidate for operator decision
        cluster_feas_candidates.sort(
            key=lambda x: (x["feasible_or_not"] == "Feasible", x["feasibility_score"]),
            reverse=True,
        )
        best = cluster_feas_candidates[0]
        alt = cluster_feas_candidates[1] if len(cluster_feas_candidates) > 1 else None
        rec_id = f"REC_{op_counter:04d}"

        if is_flagship:
            if clu["office_time_flag"] == 0 and clu["_multi_hint"] == "1 bus of Route 78 + 1 bus of Route 3":
                action = "Modified & Approved"
                final_route = "bus_78"
                sec_route = "bus_3"
                buses_alloc = 2
                alloc_sum = "1 bus of Route 78 + 1 bus of Route 3"
                op_reason = "Normal-time occupancy is 1-2%; operator allotted 1 bus of Route 78 (Sodepur/Belgharia leg) and 1 bus of Route 3 (Sealdah leg)"
                pax_msg = f"Bus 78 and Bus 3 have been allotted for your {clu['preferred_detour_time']} detour request."
            elif clu["office_time_flag"] == 0:
                action = "Approved"
                final_route = "bus_78"
                sec_route = "NONE"
                buses_alloc = 2
                alloc_sum = "2 buses of Route 78"
                op_reason = "Normal-time occupancy is 1-2%; operator approved detour with 2 buses of Route 78 for 20 office commuters"
                pax_msg = f"Bus 78 (2 buses) has been allotted for your {clu['preferred_detour_time']} detour request."
            else:
                action = "Rejected"
                final_route = "NONE"
                sec_route = "NONE"
                buses_alloc = 0
                alloc_sum = "0 buses (Office peak ~100% full)"
                op_reason = "Office-time occupancy is ~98% on Route 78 and AC-20; no spare bus available for detour"
                pax_msg = f"Detour request at {clu['preferred_detour_time']} declined due to near-100% office-peak occupancy."
        elif best["feasible_or_not"] == "Feasible":
            roll = rng.random()
            if roll < 0.72:
                action = "Approved"
                final_route = best["route_id"]
                sec_route = "NONE"
                buses_alloc = 2 if pax >= 14 else 1
                alloc_sum = f"{buses_alloc} bus(es) of Route {best['route_name']}"
                op_reason = f"Operator approved {clu['requested_time_period']} detour; low occupancy headroom and acceptable detour cost"
                pax_msg = f"Bus {best['route_name']} ({alloc_sum}) has been allotted for your {clu['preferred_detour_time']} request."
            elif roll < 0.90:
                action = "Modified & Approved"
                final_route = best["route_id"]
                sec_route = alt["route_id"] if alt else "NONE"
                buses_alloc = 2 if sec_route != "NONE" else 1
                alloc_sum = (
                    f"1 bus of Route {best['route_name']} + 1 bus of Route {alt['route_name']}"
                    if alt
                    else f"1 bus of Route {best['route_name']}"
                )
                op_reason = "Operator split demand across complementary routes to cover multi-destination stops"
                pax_msg = f"{alloc_sum} allotted for your {clu['preferred_detour_time']} request."
            else:
                action = "Rejected"
                final_route = "NONE"
                sec_route = "NONE"
                buses_alloc = 0
                alloc_sum = "0 buses (Operator declined)"
                op_reason = "Operator declined detour due to temporary corridor bottleneck"
                pax_msg = f"Route {best['route_name']} detour unavailable for {clu['preferred_detour_time']}; standard schedule applies."
        else:
            if rng.random() < 0.14 and best["stop_order_valid"] == 1:
                action = "Modified & Approved"
                final_route = best["route_id"]
                sec_route = "NONE"
                buses_alloc = 1
                alloc_sum = f"1 reserve bus on Route {best['route_name']}"
                op_reason = "Office-peak occupancy near 100%, so operator deployed 1 reserve depot bus"
                pax_msg = f"Reserve Bus {best['route_name']} has been allotted for your {clu['preferred_detour_time']} request."
            else:
                action = "Rejected"
                final_route = "NONE"
                sec_route = "NONE"
                buses_alloc = 0
                alloc_sum = "0 buses (Feasibility rejected)"
                op_reason = f"Rejected: {best['rejection_reason']}"
                pax_msg = f"Detour request could not be accommodated at {clu['preferred_detour_time']} ({best['rejection_reason']})."

        dec_dt = base_date + timedelta(
            days=rng.randint(0, 20),
            hours=int(slot[:2]),
            minutes=rng.randint(5, 55),
        )
        decision_rows.append(
            {
                "decision_id": f"DEC_{op_counter:04d}",
                "recommendation_id": rec_id,
                "cluster_id": cid,
                "feasibility_id": best["feasibility_id"],
                "suggested_route_id": best["route_id"],
                "recommended_rank": 1,
                "operator_approved_or_rejected": action,
                "final_allocated_bus_route": final_route,
                "secondary_allocated_route": sec_route,
                "number_of_buses_allocated": buses_alloc,
                "allocation_summary": alloc_sum,
                "operator_reason": op_reason,
                "passenger_notification_message": pax_msg,
                "decision_time": dec_dt.strftime("%Y-%m-%d %H:%M"),
                "decision_latency_min": round(rng.uniform(1.2, 6.5), 1),
            }
        )
        op_counter += 1

    for c in cluster_rows:
        c.pop("_seed_route_id", None)
        c.pop("_alt_route_id", None)
        c.pop("_multi_hint", None)

    clusters_df = pd.DataFrame(cluster_rows)
    feas_df = pd.DataFrame(feas_rows)
    detour_df = pd.DataFrame(detour_rows)
    decision_df = pd.DataFrame(decision_rows)

    # ------------------------------------------------------------------
    # 7. Historical Demand Dataset (245 rows for adaptive learning)
    # ------------------------------------------------------------------
    dec_map = decision_df.set_index("cluster_id").to_dict("index")
    det_by_fea = detour_df.set_index("feasibility_id").to_dict("index")

    hist_rows = []
    seen_keys = set()
    h_counter = 1

    for clu in cluster_rows:
        cid = clu["cluster_id"]
        dec = dec_map[cid]
        det = det_by_fea[dec["feasibility_id"]]
        day_name = rng.choice([d for d, dt in DAYS_OF_WEEK if dt == clu["day_type"]])
        key = (clu["source_stop_id"], clu["destination_stop_id"], clu["cluster_time_window"], day_name)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        approved = 1 if "Approved" in dec["operator_approved_or_rejected"] else 0
        prior_acc = round(rng.uniform(0.72, 0.95), 2) if approved else round(rng.uniform(0.15, 0.45), 2)
        freq = clu["historical_demand_freq"]
        pattern = "Recurring Daily Peak" if (clu["office_time_flag"] == 1 and freq >= 45) else ("Recurring Corridor" if freq >= 25 else "Occasional")

        hist_rows.append(
            {
                "history_id": f"HIS_{h_counter:04d}",
                "source_stop": clu["source_area"],
                "source_stop_id": clu["source_stop_id"],
                "destination_stop": clu["destination_area"],
                "destination_stop_id": clu["destination_stop_id"],
                "time_of_day": clu["cluster_time_window"],
                "day_of_week": day_name,
                "avg_passenger_count": round(clu["total_passengers"] * rng.uniform(0.85, 1.20), 1),
                "request_frequency": freq,
                "repeated_demand_pattern": pattern,
                "prior_acceptance_rate": prior_acc,
                "avg_detour_cost_score": det["detour_cost_score"],
                "recommended_route_id": dec["suggested_route_id"],
            }
        )
        h_counter += 1

    while len(hist_rows) < 420:
        rid = rng.choice(pool_routes)
        sids = route_stop_lists[rid]
        if len(sids) < 3:
            continue
        i1, i2 = sorted(rng.sample(range(len(sids)), 2))
        s1, s2 = sids[i1], sids[i2]
        slot, _, _, is_off, _ = rng.choice(TIME_SLOTS)
        day_name, day_type = rng.choice(DAYS_OF_WEEK)
        key = (s1, s2, slot, day_name)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        freq = rng.randint(15, 85) if (day_type == "Weekday" and is_off == 1) else rng.randint(5, 40)
        pattern = "Recurring Daily Peak" if (day_type == "Weekday" and is_off == 1 and freq >= 45) else "Recurring Corridor"
        hist_rows.append(
            {
                "history_id": f"HIS_{h_counter:04d}",
                "source_stop": stops_map[s1]["stop_name"],
                "source_stop_id": s1,
                "destination_stop": stops_map[s2]["stop_name"],
                "destination_stop_id": s2,
                "time_of_day": slot,
                "day_of_week": day_name,
                "avg_passenger_count": round(rng.uniform(2.0, 14.5), 1),
                "request_frequency": freq,
                "repeated_demand_pattern": pattern,
                "prior_acceptance_rate": round(rng.uniform(0.45, 0.90), 2),
                "avg_detour_cost_score": round(rng.uniform(0.8, 3.6), 3),
                "recommended_route_id": rid,
            }
        )
        h_counter += 1

    hist_df = pd.DataFrame(hist_rows)

    # ------------------------------------------------------------------
    # 8. Commuter Survey Dataset (250 rows aligned to Google Form schema)
    #    Schema matches: "Kolkata Commuter Travel Patterns and Demand-Responsive Bus Services"
    # ------------------------------------------------------------------
    survey_rows = []
    survey_routes = ["78", "AC-20", "3", "C36", "AC-1", "AC-5", "AC-12", "S-5", "S-9C", "12C/1", ""]
    bus_type_map = {
        "AC": "AC bus",
        "WBTC Non-AC": "State-run bus",
        "Private Non-AC": "Private bus",
        "Minibus": "Mini bus",
    }
    survey_improvements = [
        "Shorter waiting times and minor detours near Esplanade during non-peak hours",
        "Better seat availability and extra buses during morning and evening office peak",
        "Live bus arrival updates and direct connectivity to Sealdah and Salt Lake",
        "Less overcrowding on Route 78 and Sodepur-Esplanade corridor",
        "Allow group detour booking for office commuters",
        "More frequent AC and State-run buses during midday",
        "Direct feeder connections from Park Street and Esplanade without mode changes",
    ]
    esplanade_stop_ids = [s for s in route_stop_lists.get("bus_78", []) + route_stop_lists.get("bus_ac20", []) + route_stop_lists.get("bus_3", []) if s in stops_map]
    esplanade_stop_ids = list(dict.fromkeys(esplanade_stop_ids))

    for s_idx in range(1, 401):
        rid = rng.choice(pool_routes)
        rinfo = static_map[rid]
        sids = route_stop_lists.get(rid, esplanade_stop_ids)
        if len(sids) >= 2:
            if "bus_esplanade" in sids and rng.random() < 0.55:
                esp_pos = sids.index("bus_esplanade")
                others = [i for i in range(len(sids)) if i != esp_pos]
                other_pos = rng.choice(others)
                src_sid, dst_sid = (sids[esp_pos], sids[other_pos]) if esp_pos < other_pos else (sids[other_pos], sids[esp_pos])
            else:
                i1, i2 = sorted(rng.sample(range(len(sids)), 2))
                src_sid, dst_sid = sids[i1], sids[i2]
        else:
            src_sid, dst_sid = "bus_esplanade", "bus_sodepur"

        start_area = stops_map[src_sid]["stop_name"]
        dest_area = stops_map[dst_sid]["stop_name"]

        purpose = rng.choices(
            ["Work or office", "Education or college", "Business or commercial activities", "Shopping or personal errands", "Medical visits", "Leisure or social activities"],
            weights=[44, 22, 12, 11, 6, 5],
        )[0]
        is_commuter_peak = purpose in ("Work or office", "Education or college")
        freq = rng.choices(
            ["Daily", "4–6 days a week", "1–3 days a week", "A few times a month", "Rarely"],
            weights=[38, 28, 18, 11, 5],
        )[0]
        journey_time = rng.choices(
            ["6:00 AM–9:00 AM", "9:00 AM–12:00 PM", "12:00 PM–4:00 PM", "4:00 PM–7:00 PM", "7:00 PM–10:00 PM", "Before 6:00 AM", "After 10:00 PM"],
            weights=[20, 24, 18, 22, 10, 4, 2],
        )[0]
        useful_period = (
            "Morning peak" if journey_time in ("6:00 AM–9:00 AM", "9:00 AM–12:00 PM")
            else ("Evening peak" if journey_time == "4:00 PM–7:00 PM"
                  else ("Midday" if journey_time == "12:00 PM–4:00 PM" else "Late evening"))
        )
        days_travel = (
            "Monday; Tuesday; Wednesday; Thursday; Friday"
            if is_commuter_peak and rng.random() < 0.72
            else rng.choice(["Monday; Wednesday; Friday", "Monday; Tuesday; Wednesday; Thursday; Friday; Saturday", "Saturday; Sunday", "No fixed schedule"])
        )
        group_sz = rng.choices(
            ["1 person", "2 people", "3 people", "4 people", "5 or more people"],
            weights=[45, 25, 13, 9, 8],
        )[0]
        willing_drt = rng.choices(
            ["Definitely yes", "Probably yes", "Not sure", "Probably not", "Definitely not"],
            weights=[36, 38, 15, 7, 4],
        )[0]

        survey_rows.append(
            {
                "response_id": f"SUR_{s_idx:04d}",
                "bus_usage_frequency": freq,
                "primary_purpose": purpose,
                "start_locality": start_area,
                "destination_locality": dest_area,
                "bus_type_used": bus_type_map.get(rinfo["route_type"], "Private bus"),
                "usual_route_number": rinfo["route_name"] if rng.random() < 0.78 else rng.choice(survey_routes),
                "boarding_stop": start_area,
                "alighting_stop": dest_area,
                "usual_journey_start_time": journey_time,
                "travel_days": days_travel,
                "group_size": group_sz,
                "trip_direction_type": rng.choices(["Return trip", "One-way", "It varies"], weights=[54, 30, 16])[0],
                "journey_repetition_frequency": rng.choices(["Once every day", "Several times a week", "More than once a day", "About once a week", "Occasionally"], weights=[36, 28, 14, 12, 10])[0],
                "usual_wait_time": rng.choices(["Less than 5 minutes", "5–10 minutes", "11–20 minutes", "21–30 minutes", "More than 30 minutes", "It varies / I am not sure"], weights=[10, 26, 34, 16, 8, 6])[0],
                "usual_in_vehicle_time": rng.choices(["15–30 minutes", "31–45 minutes", "46–60 minutes", "More than 60 minutes", "Less than 15 minutes", "It varies considerably"], weights=[24, 30, 20, 12, 8, 6])[0],
                "crowding_frequency": rng.choices(["Always", "Often", "Sometimes", "Rarely", "Never"], weights=[28, 34, 24, 10, 4])[0] if is_commuter_peak else rng.choices(["Often", "Sometimes", "Rarely", "Never"], weights=[18, 38, 30, 14])[0],
                "transfer_mode_needed_freq": rng.choices(["Often", "Sometimes", "Almost always", "Rarely", "Never"], weights=[26, 34, 18, 15, 7])[0],
                "route_ends_early_freq": rng.choices(["Sometimes", "Often", "Rarely", "Almost always", "Never"], weights=[32, 24, 22, 12, 10])[0],
                "biggest_bus_difficulty": rng.choices(["Overcrowding", "Long waiting times", "The route does not go close enough to my destination", "Need to change buses or transport modes", "Traffic-related delays", "Unreliable bus arrival times", "Limited service at certain times"], weights=[24, 20, 18, 14, 12, 7, 5])[0],
                "avoided_bus_due_to_route_or_time": rng.choices(["Frequently", "Sometimes", "Rarely", "Never"], weights=[26, 42, 22, 10])[0],
                "would_use_diversion_service": willing_drt,
                "max_extra_in_vehicle_time": rng.choices(["Up to 5 minutes", "6–10 minutes", "11–15 minutes", "None", "More than 15 minutes"], weights=[38, 36, 14, 7, 5])[0],
                "max_extra_waiting_time": rng.choices(["Up to 5 minutes", "6–10 minutes", "11–15 minutes", "None", "More than 15 minutes"], weights=[42, 34, 12, 8, 4])[0],
                "max_walk_to_pickup": rng.choices(["Up to 5 minutes", "6–10 minutes", "Only if very close", "11–15 minutes", "I would not walk to a different stop"], weights=[40, 28, 16, 9, 7])[0],
                "reasonable_diversion_distance": rng.choices(["1–2 km", "2–3 km", "Less than 1 km", "It depends on the journey", "No additional distance"], weights=[34, 26, 20, 14, 6])[0],
                "most_useful_time_period": useful_period if rng.random() < 0.75 else "Throughout the day",
                "acceptable_onboard_delay": rng.choices(["Yes, up to 5 minutes", "Yes, up to 10 minutes", "Only a negligible delay", "It depends on the circumstances", "No additional delay"], weights=[42, 22, 18, 10, 8])[0],
                "requested_improvement_comment": rng.choice(survey_improvements),
            }
        )
    survey_df = pd.DataFrame(survey_rows)

    outputs = {
        "stop_to_stop_segments.csv": seg_df,
        "passenger_requests.csv": req_df,
        "static_route_capacity_profiles.csv": static_df,
        "occupancy_profiles.csv": occ_df,
        "demand_clusters.csv": clusters_df,
        "feasibility_results.csv": feas_df,
        "detour_costs.csv": detour_df,
        "operator_decisions.csv": decision_df,
        "historical_demand.csv": hist_df,
        "commuter_survey_responses.csv": survey_df,
    }

    for fname, df in outputs.items():
        fpath = OUT_DIR / fname
        df.to_csv(fpath, index=False)
        print(f"Wrote {fname}: {len(df)} rows x {len(df.columns)} cols -> {fpath}")


if __name__ == "__main__":
    main()
