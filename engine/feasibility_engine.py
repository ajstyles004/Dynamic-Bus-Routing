"""
Module 4: Hybrid Feasibility Engine & Multi-Bus Sizing Calculator.

Dynamically evaluates ALL candidate routes crossing or starting from the cluster's
source hub (e.g., all 233 routes connected to Esplanade) without hardcoding any
single route. Evaluates full-cluster feasibility as well as partial-branch
(`split_eligible`) feasibility so divergent multi-destination clusters can be
split cleanly across complementary Esplanade routes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import pandas as pd

from engine.clustering import DemandCluster
from engine.data_loader import TransitContext
from engine.detour_engine import DetourCostEngine, DetourEvaluation


@dataclass
class FeasibilityCandidate:
    feasibility_id: str
    cluster_id: str
    route_id: str
    route_name: str
    direction: int
    route_compatible: int
    stop_order_valid: int
    expected_occupancy_percent: int
    available_seats_estimate: int
    buses_needed_estimate: int
    capacity_fit: int
    time_fit: int
    occupancy_fit: float
    feasibility_score: float
    ml_feasibility_prob: float
    feasible_or_not: str
    split_eligible: bool
    acceptance_reason: str
    rejection_reason: str
    estimated_wait_time_min: float
    detour: DetourEvaluation
    covered_destinations: List[str]
    notification_stage_1: str
    bus_access_class: str = "Standard_City_Corridor"
    equity_priority_zone: str = "Standard"
    connectivity_gap_index: float = 0.55
    traffic_congestion_risk: str = "Medium"


class FeasibilityEngine:
    """Evaluates route feasibility across all matching network routes."""

    MAX_DETOUR_KM = 4.5
    MIN_FEASIBILITY_SCORE = 0.62

    def __init__(self, ctx: TransitContext, detour_engine: DetourCostEngine) -> None:
        self.ctx = ctx
        self.detour_engine = detour_engine
        self._counter = 1

    def get_occupancy_percent(self, route_id: str, time_window: str, day_type: str) -> int:
        exact = self.ctx.occ_exact.get((route_id, time_window, day_type))
        if exact is not None:
            return exact
        return self.ctx.occ_group_baseline.get((time_window, day_type), 50)

    def _best_direction_for_cluster(
        self,
        route_id: str,
        source_sid: str,
        dest_counts: Dict[str, int],
    ) -> Tuple[int, bool, List[str]]:
        """
        Determine the valid direction (0 or 1) for a route from `source_sid`
        toward the cluster destinations, checking ONLY downstream stops.
        """
        best_dir = 0
        best_score = (-1, -999.0)
        best_covered: List[str] = []
        valid_any = False

        for d in (0, 1):
            sids = self.ctx.route_dir_stops.get((route_id, d), [])
            if not sids:
                continue

            src_idx = -1
            for i, s in enumerate(sids):
                if self.detour_engine.is_same_locality(source_sid, s):
                    src_idx = i
                    break
            if src_idx < 0 or src_idx >= len(sids) - 1:
                continue

            covered = []
            covered_pax = 0
            dist_sum = 0.0
            for dsid, pax in dest_counts.items():
                d_km, _ = self.detour_engine.min_distance_to_downstream_km(
                    dsid, route_id, d, source_sid
                )
                dist_sum += d_km
                if d_km <= 2.6:
                    covered.append(dsid)
                    covered_pax += pax

            dir_valid = len(covered) > 0
            score = (covered_pax, -dist_sum)
            if dir_valid and score > best_score:
                best_score = score
                best_dir = d
                best_covered = covered
                valid_any = True

        return best_dir, valid_any, best_covered

    def evaluate_cluster(
        self,
        cluster: DemandCluster,
        max_candidates: int = 120,
    ) -> List[FeasibilityCandidate]:
        """
        Discover and evaluate candidate routes serving `cluster.source_stop_id`
        (covering all matching Esplanade routes and bidirectional stop sequences).
        """
        src_sid = cluster.source_stop_id
        candidate_set = set(self.ctx.stop_to_routes.get(src_sid, []))
        # Also include locality-equivalent terminal routes (e.g., B.B.D. Bagh / Dalhousie)
        for sid_other in self.ctx.stop_to_routes:
            if sid_other != src_sid and self.detour_engine.is_same_locality(src_sid, sid_other):
                candidate_set.update(self.ctx.stop_to_routes[sid_other])

        dest_sids = list(cluster.destination_counts.keys())

        def overlap_rank(rid: str) -> Tuple[int, int]:
            s0 = self.ctx.route_dir_stops.get((rid, 0), [])
            hits = sum(
                1 for d in dest_sids
                if any(self.detour_engine.is_same_locality(d, rs) for rs in s0)
            )
            return (-hits, 0 if rid in self.ctx.esplanade_routes else 1)

        candidate_rids = sorted(candidate_set, key=overlap_rank)[:max_candidates]

        results: List[FeasibilityCandidate] = []
        for rid in candidate_rids:
            rinfo = self.ctx.static_by_route.get(rid)
            if not rinfo:
                continue

            eval_dir, order_ok, covered_dests = self._best_direction_for_cluster(
                rid, src_sid, cluster.destination_counts
            )
            route_compat = 1 if len(covered_dests) > 0 else 0

            occ_pct = self.get_occupancy_percent(
                rid, cluster.cluster_time_window, cluster.day_type
            )
            tot_cap = int(rinfo["total_capacity"])
            avail_seats = max(0, int(round(tot_cap * (1.0 - occ_pct / 100.0))))
            cap_fit = 1 if avail_seats >= cluster.total_passengers else 0
            buses_needed = (
                max(1, math.ceil(cluster.total_passengers / max(1, avail_seats)))
                if avail_seats > 0
                else max(1, math.ceil(cluster.total_passengers / 15))
            )

            detour = self.detour_engine.evaluate_route_detour(
                route_id=rid,
                direction=eval_dir,
                source_stop_id=src_sid,
                dest_counts=cluster.destination_counts,
                expected_occ_pct=occ_pct,
                avail_seats=avail_seats,
            )

            time_fit = 1 if (cluster.office_time_flag == 0 or cluster.demand_score >= 0.50) else 0
            occ_fit = round(max(0.01, 1.0 - occ_pct / 100.0), 3)
            wait_time = round(float(rinfo["headway_min_peak"]) * 0.65, 1)

            feas_score = round(
                0.30 * route_compat
                + 0.25 * cap_fit
                + 0.15 * time_fit
                + 0.15 * occ_fit
                + 0.15 * cluster.demand_score,
                3,
            )

            seg_s = self.ctx.route_seg_stats.get(rid, self.ctx.global_seg_stats)
            row_full = {
                "route_compatible": route_compat,
                "stop_order_valid": int(order_ok),
                "expected_occupancy_percent": occ_pct,
                "available_seats_estimate": avail_seats,
                "buses_needed_estimate": min(buses_needed, 5),
                "estimated_wait_time_min": wait_time,
                "estimated_detour_distance_km": detour.extra_distance_km,
                "estimated_detour_time_min": detour.extra_time_min,
                "total_passengers": cluster.total_passengers,
                "request_count": cluster.request_count,
                "office_time_flag": cluster.office_time_flag,
                "demand_score": cluster.demand_score,
                "esplanade_hub_flag": int(src_sid == "bus_esplanade" or "bus_esplanade" in cluster.destination_counts),
                "hist_prior_acceptance_rate": cluster.hist_prior_acceptance_rate,
                "total_capacity": tot_cap,
                "seating_capacity": int(rinfo["seating_capacity"]),
                "headway_min_peak": float(rinfo["headway_min_peak"]),
                "estimated_route_length_km": float(rinfo["estimated_route_length_km"]),
                "estimated_route_time_min": float(rinfo["estimated_route_time_min"]),
                "route_avg_seg_km": seg_s["route_avg_seg_km"],
                "route_max_seg_km": seg_s["route_max_seg_km"],
                "route_avg_seg_min": seg_s["route_avg_seg_min"],
                "slot_avail_cap_factor": round(max(0.01, 1.0 - occ_pct / 100.0), 3),
                "seat_margin": avail_seats - cluster.total_passengers,
                "occupancy_headroom_ratio": round(avail_seats / max(1, tot_cap), 4),
                "route_type": str(rinfo["route_type"]),
                "corridor_zone": str(rinfo["corridor_zone"]),
            }
            sel_cols = self.ctx.selected_features["feasibility_prediction"]
            X_fea = pd.DataFrame([{c: row_full[c] for c in sel_cols}])
            ml_prob = round(float(self.ctx.feasibility_clf.predict_proba(X_fea)[0, 1]), 3)

            route_max_km = min(self.MAX_DETOUR_KM, float(rinfo.get("max_detour_distance_km", self.MAX_DETOUR_KM)))
            route_max_min = max(
                float(rinfo.get("max_detour_time_min", 12.0)) + 2.5,
                route_max_km * 3.0 + 1.5,
            )
            access_class = str(rinfo.get("bus_access_class", "Standard_City_Corridor"))
            arterial_ok = not (access_class == "Major_Arterial_Only" and detour.extra_distance_km > 1.5)
            time_cap_ok = detour.extra_distance_km == 0.0 or detour.extra_time_min <= route_max_min

            hard_pass = bool(
                route_compat == 1
                and order_ok
                and cap_fit == 1
                and arterial_ok
                and time_cap_ok
                and detour.extra_distance_km <= route_max_km
            )
            is_feasible = hard_pass and feas_score >= self.MIN_FEASIBILITY_SCORE

            # Check if route can serve a strict subset in a Split-Route allocation
            subset_pax = sum(cluster.destination_counts[d] for d in covered_dests)
            split_ok = bool(
                len(covered_dests) >= 1
                and order_ok
                and avail_seats >= max(1, min(subset_pax, avail_seats))
                and cap_fit == 1
            )
            if len(covered_dests) >= 1 and order_ok and avail_seats >= subset_pax and avail_seats > 0:
                # Even if a single route couldn't fit all destinations, it fits its covered subset!
                split_ok = True
            else:
                split_ok = False

            rname = str(rinfo["route_name"])
            if is_feasible:
                acc_reason = (
                    f"{cluster.requested_time_period} ({occ_pct}% occupied, {avail_seats} seats free); "
                    f"stop order valid (dir {eval_dir}); detour +{detour.extra_distance_km} km / +{detour.extra_time_min} min"
                )
                rej_reason = ""
                notif1 = f"The route is feasible to detour and bus No. {rname} has been contacted based on demand."
            else:
                reasons = []
                if route_compat == 0 or not order_ok:
                    reasons.append("Stops incompatible or reverse direction relative to cluster destinations")
                if cap_fit == 0:
                    reasons.append(
                        f"{cluster.requested_time_period} occupancy near full ({occ_pct}% occupied, only {avail_seats} seats free for {cluster.total_passengers} pax)"
                    )
                if detour.extra_distance_km > route_max_km:
                    reasons.append(f"Excessive full-cluster detour ({detour.extra_distance_km} km > {route_max_km} km route cap)")
                if not arterial_ok:
                    reasons.append("Express/Major-Arterial route restricted from off-corridor local street detour")
                if not time_cap_ok:
                    reasons.append(f"Detour delay ({detour.extra_time_min} min) exceeds route cap ({route_max_min} min)")
                if not reasons:
                    reasons.append(f"Feasibility score {feas_score} below threshold {self.MIN_FEASIBILITY_SCORE}")
                acc_reason = ""
                rej_reason = "; ".join(reasons)
                notif1 = f"Route {rname} cannot serve all stops alone ({rej_reason})."

            fid = f"LIVE_FEA_{self._counter:04d}"
            self._counter += 1

            results.append(
                FeasibilityCandidate(
                    feasibility_id=fid,
                    cluster_id=cluster.cluster_id,
                    route_id=rid,
                    route_name=rname,
                    direction=eval_dir,
                    route_compatible=route_compat,
                    stop_order_valid=int(order_ok),
                    expected_occupancy_percent=occ_pct,
                    available_seats_estimate=avail_seats,
                    buses_needed_estimate=buses_needed,
                    capacity_fit=cap_fit,
                    time_fit=time_fit,
                    occupancy_fit=occ_fit,
                    feasibility_score=feas_score,
                    ml_feasibility_prob=ml_prob,
                    feasible_or_not="Feasible" if is_feasible else "Not Feasible",
                    split_eligible=split_ok,
                    acceptance_reason=acc_reason,
                    rejection_reason=rej_reason,
                    estimated_wait_time_min=wait_time,
                    detour=detour,
                    covered_destinations=covered_dests,
                    notification_stage_1=notif1,
                    bus_access_class=access_class,
                    equity_priority_zone=str(rinfo.get("equity_priority_zone", "Standard")),
                    connectivity_gap_index=float(rinfo.get("connectivity_gap_index", 0.55)),
                    traffic_congestion_risk=str(rinfo.get("traffic_congestion_risk", "Medium")),
                )
            )

        results.sort(
            key=lambda c: (
                c.feasible_or_not == "Feasible",
                c.split_eligible,
                len(c.covered_destinations),
                c.feasibility_score,
                -c.detour.detour_cost_score,
            ),
            reverse=True,
        )
        return results
