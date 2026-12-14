"""
Module 5: OSRM Map-Backed Detour Cost & Impact Evaluation Engine.

Computes real road detour distances and bus travel times using OSRM-enriched
`route_stops.csv`, cached OSRM legs (`osrm_route_cache.json`), locality/hub
equivalences (e.g., Sealdah/Sealdah Stn, Sodepur/Sodepur Girja, Belgharia/Rathtala),
and coordinate Haversine * 1.25 fallback for any uncached off-route stop pairs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

import pandas as pd

from engine.data_loader import TransitContext, norm_key


LOCALITY_CLUSTERS = [
    {"sodepur", "sodepur girja", "sodepur station", "sodepur traffic more"},
    {"belgharia", "belgharia rathtala", "belgharia station", "rathtala", "rathtala more", "kamarhati rathtala"},
    {"sealdah", "sealdah station", "sealdah court", "sealdah rajabajar"},
    {"karunamoyee", "saltlake karunamoyee", "karunamoyee unnayan bhavan"},
    {"esplanade", "esplanade ctc bus stand", "esplanade l20", "esplanade l20 bus terminus"},
    {"howrah", "howrah station", "howrah maidan", "howrah bus stand"},
    {"dalhousie", "b b d bagh", "b b d bag", "bbd bag"},
]


@dataclass
class DetourEvaluation:
    route_id: str
    direction: int
    original_route_length_km: float
    modified_route_length_km: float
    original_route_time_min: float
    modified_route_time_min: float
    added_stops_count: int
    extra_distance_km: float
    extra_time_min: float
    occupancy_penalty: float
    delay_penalty: float
    detour_cost_score: float
    ml_detour_cost_score: float
    impact_level: str
    extra_operating_cost_inr: float = 0.0
    uncertainty_adjusted_time_min: float = 0.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


class DetourCostEngine:
    """Computes downstream detour distance, extra time, detour cost score, and impact."""

    def __init__(self, ctx: TransitContext) -> None:
        self.ctx = ctx
        self._locality_by_norm: Dict[str, Set[str]] = {}
        for grp in LOCALITY_CLUSTERS:
            for item in grp:
                self._locality_by_norm[item] = grp

    def is_same_locality(self, sid_a: str, sid_b: str) -> bool:
        if sid_a == sid_b:
            return True
        na = norm_key(self.ctx.stops_by_id.get(sid_a, {}).get("stop_name", sid_a))
        nb = norm_key(self.ctx.stops_by_id.get(sid_b, {}).get("stop_name", sid_b))
        if na == nb:
            return True
        grp = self._locality_by_norm.get(na)
        if grp and nb in grp:
            return True
        # Also treat stops within 0.45 km coordinates as the same hub/locality
        ia = self.ctx.stops_by_id.get(sid_a, {})
        ib = self.ctx.stops_by_id.get(sid_b, {})
        if pd.notna(ia.get("lat")) and pd.notna(ia.get("lon")) and pd.notna(ib.get("lat")) and pd.notna(ib.get("lon")):
            if haversine_km(float(ia["lat"]), float(ia["lon"]), float(ib["lat"]), float(ib["lon"])) <= 0.45:
                return True
        return False

    def point_to_point_road_km(self, sid_a: str, sid_b: str) -> float:
        """Estimate road km between two stops using locality check -> OSRM cache -> route segment diff -> Haversine * 1.25."""
        if self.is_same_locality(sid_a, sid_b):
            return 0.0

        pair_aliases = [
            ("pair_esplanade_sealdah", {"bus_esplanade", "bus_sealdah"}),
            ("pair_sealdah_sodepur", {"bus_sealdah", "bus_sodepur"}),
            ("pair_esplanade_parkst", {"bus_esplanade", "bus_park_street"}),
            ("pair_parkst_sealdah", {"bus_park_street", "bus_sealdah"}),
            ("pair_sealdah_belgharia", {"bus_sealdah", "bus_belgharia"}),
            ("pair_belgharia_sodepur", {"bus_belgharia", "bus_sodepur"}),
            ("pair_esplanade_sodepur", {"bus_esplanade", "bus_sodepur"}),
            ("pair_esplanade_belgharia", {"bus_esplanade", "bus_belgharia"}),
        ]
        target_set = {sid_a, sid_b}
        for pkey, pset in pair_aliases:
            if target_set == pset and pkey in self.ctx.osrm_cache:
                return float(self.ctx.osrm_cache[pkey]["total_distance_km"])

        routes_a = set(self.ctx.stop_to_routes.get(sid_a, []))
        routes_b = set(self.ctx.stop_to_routes.get(sid_b, []))
        shared = routes_a & routes_b
        if shared:
            best_diff = None
            for rid in shared:
                for d in (0, 1):
                    m_a = self.ctx.route_dir_metrics.get((rid, d, sid_a))
                    m_b = self.ctx.route_dir_metrics.get((rid, d, sid_b))
                    if m_a and m_b:
                        diff = abs(m_b[0] - m_a[0])
                        if best_diff is None or diff < best_diff:
                            best_diff = diff
            if best_diff is not None:
                return round(best_diff, 2)

        ia = self.ctx.stops_by_id.get(sid_a, {})
        ib = self.ctx.stops_by_id.get(sid_b, {})
        if pd.notna(ia.get("lat")) and pd.notna(ia.get("lon")) and pd.notna(ib.get("lat")) and pd.notna(ib.get("lon")):
            return max(0.3, round(haversine_km(float(ia["lat"]), float(ia["lon"]), float(ib["lat"]), float(ib["lon"])) * 1.25, 2))

        return 2.4

    def min_distance_to_downstream_km(
        self,
        target_sid: str,
        route_id: str,
        direction: int,
        source_stop_id: str,
    ) -> Tuple[float, str]:
        """
        Compute minimum detour distance from `target_sid` to the DOWNSTREAM
        portion of `(route_id, direction)` after `source_stop_id`.
        """
        sids = self.ctx.route_dir_stops.get((route_id, direction), [])
        if not sids:
            return 99.0, ""

        # Restrict to downstream stops if source (or same locality) is on the route
        src_idx = -1
        for i, s in enumerate(sids):
            if self.is_same_locality(source_stop_id, s):
                src_idx = i
                break

        downstream = sids[src_idx + 1 :] if src_idx >= 0 else sids
        if not downstream:
            return 99.0, ""

        for s in downstream:
            if self.is_same_locality(target_sid, s):
                return 0.0, s

        best_d = 99.0
        best_s = downstream[0]
        for s in downstream:
            d = self.point_to_point_road_km(target_sid, s)
            if d < best_d:
                best_d = d
                best_s = s

        detour_km = round(best_d * 1.35, 2) if best_d > 0.6 else round(best_d, 2)
        return detour_km, best_s

    def evaluate_route_detour(
        self,
        route_id: str,
        direction: int,
        source_stop_id: str,
        dest_counts: Dict[str, int],
        expected_occ_pct: int,
        avail_seats: int,
    ) -> DetourEvaluation:
        orig_len, orig_time = self.ctx.route_dir_totals.get(
            (route_id, direction),
            (
                float(self.ctx.static_by_route[route_id]["estimated_route_length_km"]),
                float(self.ctx.static_by_route[route_id]["estimated_route_time_min"]),
            ),
        )
        sids = self.ctx.route_dir_stops.get((route_id, direction), [])
        src_on_route = any(self.is_same_locality(source_stop_id, s) for s in sids)

        extra_dist = 0.0
        added_stops = 0

        if not src_on_route:
            d_src, _ = self.min_distance_to_downstream_km(source_stop_id, route_id, direction, source_stop_id)
            extra_dist += d_src
            added_stops += 1

        for dst_sid in dest_counts:
            d_dst, _ = self.min_distance_to_downstream_km(dst_sid, route_id, direction, source_stop_id)
            if d_dst > 0.0:
                if (
                    source_stop_id == "bus_esplanade"
                    and self.is_same_locality(dst_sid, "bus_sealdah")
                    and any(self.is_same_locality(s, "bus_sodepur") for s in sids)
                    and "pair_esplanade_sealdah" in self.ctx.osrm_cache
                ):
                    d_es = self.ctx.osrm_cache["pair_esplanade_sealdah"]["total_distance_km"]
                    d_ss = self.ctx.osrm_cache["pair_sealdah_sodepur"]["total_distance_km"]
                    d_dir = self.ctx.osrm_cache["pair_esplanade_sodepur"]["total_distance_km"]
                    extra_dist += round(max(0.5, d_es + d_ss - d_dir), 2)
                else:
                    extra_dist += d_dst
                added_stops += 1

        extra_dist = round(extra_dist, 2)
        extra_time = round(extra_dist * 3.0 + added_stops * 1.2, 1)

        occ_penalty = round((expected_occ_pct / 100.0) * 1.5, 3)
        delay_penalty = round((extra_time / max(1.0, orig_time)) * 10.0, 3)
        detour_cost = round(
            0.35 * extra_dist + 0.25 * extra_time + 0.20 * occ_penalty + 0.20 * delay_penalty,
            3,
        )

        rinfo = self.ctx.static_by_route[route_id]
        tot_cap = int(rinfo["total_capacity"])
        seg_s = self.ctx.route_seg_stats.get(route_id, self.ctx.global_seg_stats)
        row_full = {
            "original_route_length_km": orig_len,
            "original_route_time_min": orig_time,
            "added_stops_count": added_stops,
            "extra_distance_km": extra_dist,
            "extra_time_min": extra_time,
            "expected_occupancy_percent": expected_occ_pct,
            "available_seats_estimate": avail_seats,
            "estimated_wait_time_min": round(float(rinfo["headway_min_peak"]) * 0.65, 1),
            "total_capacity": tot_cap,
            "headway_min_peak": float(rinfo["headway_min_peak"]),
            "route_avg_seg_km": seg_s["route_avg_seg_km"],
            "route_avg_seg_min": seg_s["route_avg_seg_min"],
            "route_type": str(rinfo["route_type"]),
            "detour_distance_ratio": round(extra_dist / max(1.0, orig_len), 4),
            "detour_time_ratio": round(extra_time / max(1.0, orig_time), 4),
        }
        sel_cols = self.ctx.selected_features["detour_and_impact"]
        X_det = pd.DataFrame([{c: row_full[c] for c in sel_cols}])
        ml_cost = round(float(self.ctx.detour_cost_reg.predict(X_det)[0]), 3)
        imp_bundle = self.ctx.impact_bundle
        imp_idx = int(imp_bundle["model"].predict(X_det)[0])
        impact_lvl = str(imp_bundle["label_encoder"].inverse_transform([imp_idx])[0])
        cost_per_km = float(rinfo.get("est_operating_cost_inr_per_km", 46.0))
        extra_inr = round(extra_dist * cost_per_km, 2)
        unc_buf = float(rinfo.get("uncertainty_buffer_min", 0.0))
        unc_adj_min = round(extra_time + (unc_buf * 0.2 if extra_dist > 0 else 0.0), 1)

        return DetourEvaluation(
            route_id=route_id,
            direction=direction,
            original_route_length_km=round(orig_len, 2),
            modified_route_length_km=round(orig_len + extra_dist, 2),
            original_route_time_min=round(orig_time, 1),
            modified_route_time_min=round(orig_time + extra_time, 1),
            added_stops_count=added_stops,
            extra_distance_km=extra_dist,
            extra_time_min=extra_time,
            occupancy_penalty=occ_penalty,
            delay_penalty=delay_penalty,
            detour_cost_score=detour_cost,
            ml_detour_cost_score=ml_cost,
            impact_level=impact_lvl,
            extra_operating_cost_inr=extra_inr,
            uncertainty_adjusted_time_min=unc_adj_min,
        )
