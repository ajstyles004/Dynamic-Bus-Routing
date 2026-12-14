"""
Module 7: Two-Stage Notifications & Adaptive Learning Service.

Handles:
- Stage-1 notification: "The route is feasible to detour and bus No. X has been contacted based on demand."
- Operator final call: Approved / Modified & Approved / Rejected
- Stage-2 notification: "Bus X has been allotted" (or split-route confirmation / rejection)
- Adaptive Learning: EMA update of `prior_acceptance_rate`, `request_frequency`, and
  `avg_detour_cost_score` in memory (and optional persistence).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List

from engine.clustering import DemandCluster
from engine.data_loader import TransitContext
from engine.optimizer import AllocationOption


@dataclass
class OperatorDecisionRecord:
    decision_id: str
    cluster_id: str
    action: str  # "Approved" | "Modified & Approved" | "Rejected"
    final_primary_route_id: str
    final_secondary_route_id: str
    buses_allocated: int
    allocation_summary: str
    operator_reason: str
    stage_2_passenger_message: str
    decision_time: str


class NotificationAndLearningService:
    """Dispatches Stage-1 & Stage-2 messages and updates historical demand priors."""

    def __init__(self, ctx: TransitContext) -> None:
        self.ctx = ctx
        self._dec_counter = 1
        self.decision_log: List[OperatorDecisionRecord] = []

    @staticmethod
    def build_stage_1_notifications(
        cluster: DemandCluster,
        top_option: AllocationOption,
    ) -> Dict[str, str]:
        return {
            "passenger_message": top_option.stage_1_message,
            "operator_message": (
                f"Cluster {cluster.cluster_id} ({cluster.total_passengers} pax at {cluster.source_area}, "
                f"{cluster.requested_time_period} {cluster.preferred_detour_time}): "
                f"Recommended -> {top_option.allocation_summary} "
                f"(Detour +{top_option.combined_detour_distance_km} km, Cost {top_option.combined_detour_cost})."
            ),
        }

    def record_operator_decision(
        self,
        cluster: DemandCluster,
        chosen_option: AllocationOption,
        action: str,
        operator_reason: str = "",
    ) -> OperatorDecisionRecord:
        did = f"LIVE_DEC_{self._dec_counter:04d}"
        self._dec_counter += 1
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M")

        if action == "Rejected":
            final_p = "NONE"
            final_s = "NONE"
            buses = 0
            alloc_sum = "0 buses (Operator declined)"
            stage2_msg = (
                f"Detour request at {cluster.preferred_detour_time} was declined by the operator "
                f"({operator_reason or 'operational constraint'})."
            )
            approved_flag = 0
        else:
            final_p = chosen_option.primary_route_id
            final_s = chosen_option.secondary_route_id
            buses = chosen_option.total_buses
            alloc_sum = chosen_option.allocation_summary
            if final_s != "NONE":
                stage2_msg = (
                    f"Bus {chosen_option.primary_route_name} and Bus {chosen_option.secondary_route_name} "
                    f"({alloc_sum}) have been allotted for your {cluster.preferred_detour_time} request."
                )
            else:
                stage2_msg = (
                    f"Bus {chosen_option.primary_route_name} ({alloc_sum}) has been allotted "
                    f"for your {cluster.preferred_detour_time} request."
                )
            approved_flag = 1

        rec = OperatorDecisionRecord(
            decision_id=did,
            cluster_id=cluster.cluster_id,
            action=action,
            final_primary_route_id=final_p,
            final_secondary_route_id=final_s,
            buses_allocated=buses,
            allocation_summary=alloc_sum,
            operator_reason=operator_reason or "Operator reviewed feasibility and seat availability.",
            stage_2_passenger_message=stage2_msg,
            decision_time=now_str,
        )
        self.decision_log.append(rec)

        # Adaptive learning update on in-memory historical_demand lookup
        for dsid in cluster.destination_counts:
            key = (
                cluster.source_stop_id,
                dsid,
                cluster.cluster_time_window,
                cluster.day_of_week,
            )
            existing = self.ctx.hist_lookup.get(key)
            if existing:
                old_rate = float(existing["prior_acceptance_rate"])
                existing["request_frequency"] = int(existing["request_frequency"]) + 1
                existing["prior_acceptance_rate"] = round(0.85 * old_rate + 0.15 * approved_flag, 3)
                old_cost = float(existing["avg_detour_cost_score"])
                existing["avg_detour_cost_score"] = round(
                    0.85 * old_cost + 0.15 * chosen_option.combined_detour_cost, 3
                )
            else:
                self.ctx.hist_lookup[key] = {
                    "history_id": f"LIVE_HIS_{len(self.ctx.hist_lookup) + 1:04d}",
                    "source_stop": cluster.source_area,
                    "source_stop_id": cluster.source_stop_id,
                    "destination_stop": str(self.ctx.stops_by_id[dsid]["stop_name"]),
                    "destination_stop_id": dsid,
                    "time_of_day": cluster.cluster_time_window,
                    "day_of_week": cluster.day_of_week,
                    "avg_passenger_count": float(cluster.destination_counts[dsid]),
                    "request_frequency": 1,
                    "repeated_demand_pattern": "Occasional",
                    "prior_acceptance_rate": 0.75 if approved_flag else 0.25,
                    "avg_detour_cost_score": chosen_option.combined_detour_cost,
                    "recommended_route_id": final_p if final_p != "NONE" else chosen_option.primary_route_id,
                }

        return rec
