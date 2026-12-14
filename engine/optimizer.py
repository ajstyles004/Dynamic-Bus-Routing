"""
Module 6: Generalized Candidate Ranker, Multi-Bus Sizing & Split-Route Optimizer.

Works dynamically across ALL feasible and split-eligible routes crossing or
starting from Esplanade (or any Kolkata hub) without hardcoding route numbers:
1. Ranks single-route multi-bus options using feasibility score, OSRM detour cost,
   and trained `route_ranker.joblib`.
2. Evaluates pairwise split-route combinations (Ra + Rb) across `Feasible` and
   `split_eligible` candidates when a cluster spans divergent destinations,
   partitioning destinations by minimum downstream OSRM detour distance and
   comparing combined cost against single-route detours.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import pandas as pd

from engine.clustering import DemandCluster
from engine.data_loader import TransitContext
from engine.detour_engine import DetourCostEngine
from engine.feasibility_engine import FeasibilityCandidate


@dataclass
class AllocationOption:
    option_type: str  # "Single-Route" | "Split-Route" | "Unfeasible"
    primary_route_id: str
    primary_route_name: str
    secondary_route_id: str
    secondary_route_name: str
    primary_buses: int
    secondary_buses: int
    total_buses: int
    allocation_summary: str
    destination_assignment: str
    combined_detour_distance_km: float
    combined_detour_cost: float
    ml_approval_prob: float
    rank_score: float
    primary_feasibility_id: str
    stage_1_message: str
    estimated_extra_cost_inr: float = 0.0
    equity_priority_zone: str = "Standard"
    relief_bus_recommended: bool = False
    relief_bus_advice: str = ""


class RouteOptimizer:
    """Selects optimal Single-Route Multi-Bus and Pairwise Split-Route allocations."""

    def __init__(self, ctx: TransitContext, detour_engine: DetourCostEngine) -> None:
        self.ctx = ctx
        self.detour_engine = detour_engine

    def _predict_approval_prob(
        self,
        cand: FeasibilityCandidate,
        cluster: DemandCluster,
    ) -> float:
        rinfo = self.ctx.static_by_route[cand.route_id]
        headway_peak = float(rinfo["headway_min_peak"])
        tot_cap = int(rinfo["total_capacity"])
        row_full = {
            "feasibility_score": cand.feasibility_score,
            "expected_occupancy_percent": cand.expected_occupancy_percent,
            "available_seats_estimate": cand.available_seats_estimate,
            "buses_needed_estimate": cand.buses_needed_estimate,
            "estimated_wait_time_min": cand.estimated_wait_time_min,
            "total_capacity": tot_cap,
            "headway_min_peak": headway_peak,
            "detour_cost_score": cand.detour.detour_cost_score,
            "extra_distance_km": cand.detour.extra_distance_km,
            "extra_time_min": cand.detour.extra_time_min,
            "total_passengers": cluster.total_passengers,
            "office_time_flag": cluster.office_time_flag,
            "demand_score": cluster.demand_score,
            "historical_demand_freq": cluster.historical_demand_freq,
            "hist_prior_acceptance_rate": cluster.hist_prior_acceptance_rate,
            "esplanade_hub_flag": int(cluster.source_stop_id == "bus_esplanade" or "bus_esplanade" in cluster.destination_counts),
            "seat_margin": cand.available_seats_estimate - cluster.total_passengers,
            "occupancy_headroom_ratio": round(cand.available_seats_estimate / max(1, tot_cap), 4),
            "route_type": str(rinfo["route_type"]),
            "impact_level": cand.detour.impact_level,
        }
        sel_cols = self.ctx.selected_features["operator_acceptance_ranker"]
        X_rnk = pd.DataFrame([{c: row_full[c] for c in sel_cols}])
        return round(float(self.ctx.route_ranker.predict_proba(X_rnk)[0, 1]), 3)

    def recommend(
        self,
        cluster: DemandCluster,
        candidates: List[FeasibilityCandidate],
    ) -> List[AllocationOption]:
        feasible = [c for c in candidates if c.feasible_or_not == "Feasible"]
        split_pool = [c for c in candidates if c.feasible_or_not == "Feasible" or c.split_eligible]

        options: List[AllocationOption] = []

        # 1. Single-Route Multi-Bus Options across feasible routes
        for cand in feasible[:8]:
            app_prob = self._predict_approval_prob(cand, cluster)
            n_buses = max(1, cand.buses_needed_estimate)
            bus_word = "bus" if n_buses == 1 else "buses"
            summary = f"{n_buses} {bus_word} of Route {cand.route_name}"
            dest_assign = f"All destinations ({cluster.destination_breakdown}) via Route {cand.route_name}"
            r_score = round(
                0.45 * cand.feasibility_score
                + 0.35 * app_prob
                + 0.04 * cand.connectivity_gap_index
                - 0.08 * cand.detour.detour_cost_score,
                4,
            )
            options.append(
                AllocationOption(
                    option_type="Single-Route",
                    primary_route_id=cand.route_id,
                    primary_route_name=cand.route_name,
                    secondary_route_id="NONE",
                    secondary_route_name="NONE",
                    primary_buses=n_buses,
                    secondary_buses=0,
                    total_buses=n_buses,
                    allocation_summary=summary,
                    destination_assignment=dest_assign,
                    combined_detour_distance_km=cand.detour.extra_distance_km,
                    combined_detour_cost=cand.detour.detour_cost_score,
                    ml_approval_prob=app_prob,
                    rank_score=r_score,
                    primary_feasibility_id=cand.feasibility_id,
                    stage_1_message=cand.notification_stage_1,
                    estimated_extra_cost_inr=round(cand.detour.extra_operating_cost_inr * n_buses, 2),
                    equity_priority_zone=cand.equity_priority_zone,
                )
            )

        # 2. Generalized Pairwise Split-Route Options across divergent branches
        dest_items = list(cluster.destination_counts.items())
        if len(dest_items) >= 2 and len(split_pool) >= 2:
            # Keep diverse top candidates (preferring distinct destination coverages)
            top_pool = split_pool[:16]
            best_splits: List[AllocationOption] = []
            for i in range(len(top_pool)):
                for j in range(i + 1, len(top_pool)):
                    ra, rb = top_pool[i], top_pool[j]
                    split_opt = self._evaluate_pair_split(cluster, ra, rb)
                    if split_opt is not None:
                        best_splits.append(split_opt)

            best_splits.sort(key=lambda o: o.rank_score, reverse=True)
            seen_pairs = set()
            dedup_splits: List[AllocationOption] = []
            for sp in best_splits:
                pkey = tuple(sorted([sp.primary_route_name, sp.secondary_route_name]))
                if pkey not in seen_pairs:
                    seen_pairs.add(pkey)
                    dedup_splits.append(sp)
            options.extend(dedup_splits[:4])

        if not options:
            top = candidates[0] if candidates else None
            compat = [c for c in candidates if c.route_compatible == 1 and c.stop_order_valid == 1]
            relief_needed = 0
            relief_hint = ""
            if compat:
                best_comp = compat[0]
                cap_each = int(self.ctx.static_by_route[best_comp.route_id]["total_capacity"])
                relief_needed = max(1, math.ceil(cluster.total_passengers / max(1, cap_each)))
                r_names = ", ".join(c.route_name for c in compat[:3])
                relief_hint = (
                    f"Regular service near full ({best_comp.expected_occupancy_percent}% occupied); "
                    f"recommend dispatching {relief_needed} depot relief bus(es) on Route {r_names}."
                )

            unfeas_opt = AllocationOption(
                option_type="Unfeasible",
                primary_route_id="NONE",
                primary_route_name="NONE",
                secondary_route_id="NONE",
                secondary_route_name="NONE",
                primary_buses=0,
                secondary_buses=0,
                total_buses=0,
                allocation_summary="0 buses (No feasible regular-service detour)",
                destination_assignment="N/A",
                combined_detour_distance_km=top.detour.extra_distance_km if top else 0.0,
                combined_detour_cost=top.detour.detour_cost_score if top else 0.0,
                ml_approval_prob=0.0,
                rank_score=0.0,
                primary_feasibility_id=top.feasibility_id if top else "",
                stage_1_message=(
                    f"{top.notification_stage_1} {relief_hint}".strip()
                    if top
                    else "No compatible route found at requested time."
                ),
                relief_bus_recommended=bool(compat),
                relief_bus_advice=relief_hint,
            )
            out_opts = [unfeas_opt]
            if compat:
                bc = compat[0]
                out_opts.append(
                    AllocationOption(
                        option_type="Relief-Bus",
                        primary_route_id=bc.route_id,
                        primary_route_name=bc.route_name,
                        secondary_route_id="NONE",
                        secondary_route_name="NONE",
                        primary_buses=relief_needed,
                        secondary_buses=0,
                        total_buses=relief_needed,
                        allocation_summary=f"{relief_needed} depot relief bus(es) of Route {bc.route_name}",
                        destination_assignment=f"Dedicated peak relief trip ({cluster.destination_breakdown}) via Route {bc.route_name}",
                        combined_detour_distance_km=bc.detour.extra_distance_km,
                        combined_detour_cost=round(bc.detour.extra_distance_km * 0.35, 3),
                        ml_approval_prob=0.65,
                        rank_score=0.45,
                        primary_feasibility_id=bc.feasibility_id,
                        stage_1_message=relief_hint,
                        estimated_extra_cost_inr=bc.detour.extra_operating_cost_inr,
                        equity_priority_zone=bc.equity_priority_zone,
                        relief_bus_recommended=True,
                        relief_bus_advice=relief_hint,
                    )
                )
            return out_opts

        options.sort(key=lambda o: o.rank_score, reverse=True)
        return options

    def _evaluate_pair_split(
        self,
        cluster: DemandCluster,
        ra: FeasibilityCandidate,
        rb: FeasibilityCandidate,
    ) -> Optional[AllocationOption]:
        """
        Partition cluster destinations D1..Dk between routes `ra` and `rb`
        by minimum downstream OSRM detour distance to each route.
        """
        dests_a: Dict[str, int] = {}
        dests_b: Dict[str, int] = {}

        for dsid, pax in cluster.destination_counts.items():
            da, _ = self.detour_engine.min_distance_to_downstream_km(
                dsid, ra.route_id, ra.direction, cluster.source_stop_id
            )
            db, _ = self.detour_engine.min_distance_to_downstream_km(
                dsid, rb.route_id, rb.direction, cluster.source_stop_id
            )
            if da <= db:
                dests_a[dsid] = pax
            else:
                dests_b[dsid] = pax

        if not dests_a or not dests_b:
            return None

        pax_a = sum(dests_a.values())
        pax_b = sum(dests_b.values())
        if ra.available_seats_estimate < pax_a or rb.available_seats_estimate < pax_b:
            return None

        buses_a = max(1, math.ceil(pax_a / max(1, ra.available_seats_estimate)))
        buses_b = max(1, math.ceil(pax_b / max(1, rb.available_seats_estimate)))

        det_a = self.detour_engine.evaluate_route_detour(
            ra.route_id, ra.direction, cluster.source_stop_id, dests_a,
            ra.expected_occupancy_percent, ra.available_seats_estimate,
        )
        det_b = self.detour_engine.evaluate_route_detour(
            rb.route_id, rb.direction, cluster.source_stop_id, dests_b,
            rb.expected_occupancy_percent, rb.available_seats_estimate,
        )

        # Split must keep each branch's detour within its route-specific hard cap
        cap_a = min(4.5, float(self.ctx.static_by_route[ra.route_id].get("max_detour_distance_km", 4.5)))
        cap_b = min(4.5, float(self.ctx.static_by_route[rb.route_id].get("max_detour_distance_km", 4.5)))
        if det_a.extra_distance_km > cap_a or det_b.extra_distance_km > cap_b:
            return None

        comb_dist = round(det_a.extra_distance_km + det_b.extra_distance_km, 2)
        comb_cost = round(det_a.detour_cost_score + det_b.detour_cost_score, 3)

        app_a = self._predict_approval_prob(ra, cluster)
        app_b = self._predict_approval_prob(rb, cluster)
        avg_app = round(0.5 * (app_a + app_b), 3)
        avg_feas = round(0.5 * (max(ra.feasibility_score, 0.75) + max(rb.feasibility_score, 0.75)), 3)
        avg_gap = 0.5 * (ra.connectivity_gap_index + rb.connectivity_gap_index)

        names_a = ", ".join(f"{self.ctx.stops_by_id[s]['stop_name']} ({p})" for s, p in dests_a.items())
        names_b = ", ".join(f"{self.ctx.stops_by_id[s]['stop_name']} ({p})" for s, p in dests_b.items())
        summary = f"{buses_a} bus of Route {ra.route_name} + {buses_b} bus of Route {rb.route_name}"
        dest_assign = f"Route {ra.route_name} -> [{names_a}] | Route {rb.route_name} -> [{names_b}]"

        r_score = round(0.45 * avg_feas + 0.35 * avg_app + 0.04 * avg_gap - 0.08 * comb_cost, 4)

        return AllocationOption(
            option_type="Split-Route",
            primary_route_id=ra.route_id,
            primary_route_name=ra.route_name,
            secondary_route_id=rb.route_id,
            secondary_route_name=rb.route_name,
            primary_buses=buses_a,
            secondary_buses=buses_b,
            total_buses=buses_a + buses_b,
            allocation_summary=summary,
            destination_assignment=dest_assign,
            combined_detour_distance_km=comb_dist,
            combined_detour_cost=comb_cost,
            ml_approval_prob=avg_app,
            rank_score=r_score,
            primary_feasibility_id=ra.feasibility_id,
            stage_1_message=(
                f"The route is feasible to detour and buses on Route {ra.route_name} and "
                f"Route {rb.route_name} have been contacted based on demand."
            ),
            estimated_extra_cost_inr=round(
                det_a.extra_operating_cost_inr * buses_a + det_b.extra_operating_cost_inr * buses_b, 2
            ),
            equity_priority_zone=ra.equity_priority_zone if ra.equity_priority_zone == "High" else rb.equity_priority_zone,
        )
