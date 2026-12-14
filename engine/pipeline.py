"""
End-to-End Transit Decision Pipeline Facade.

Wires all 7 runtime modules together:
1. RequestValidator (alias normalization + sanity + deduplication)
2. DemandAggregator (corridor-window + DBSCAN multi-destination clustering)
3. DemandScorer (ML demand_score & priority_label)
4. FeasibilityEngine (all 233 Esplanade & network routes, Office vs Normal occupancy)
5. DetourCostEngine (OSRM map distances + detour cost regression + impact classifier)
6. RouteOptimizer (generalized single-route multi-bus vs split-route optimization)
7. NotificationAndLearningService (Stage-1 / Stage-2 alerts + adaptive history update)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

from engine.clustering import DemandAggregator, DemandCluster
from engine.data_loader import BASE_DIR, TransitContext, load_transit_context
from engine.demand_scorer import DemandScorer
from engine.detour_engine import DetourCostEngine
from engine.feasibility_engine import FeasibilityCandidate, FeasibilityEngine
from engine.notifications import NotificationAndLearningService, OperatorDecisionRecord
from engine.optimizer import AllocationOption, RouteOptimizer
from engine.validator import RequestValidator, ValidatedRequest


@dataclass
class ClusterEvaluationBundle:
    cluster: DemandCluster
    candidates: List[FeasibilityCandidate]
    recommended_options: List[AllocationOption]
    stage_1_notifications: Dict[str, str]
    contacted_at_hhmm: str = ""
    active_option_index: int = 0
    sla_escalations: int = 0


class TransitDecisionPipeline:
    """High-level orchestrator for testing, simulation, and backend integration."""

    def __init__(self, base_dir: Path = BASE_DIR) -> None:
        self.ctx: TransitContext = load_transit_context(base_dir)
        self.validator = RequestValidator(self.ctx)
        self.aggregator = DemandAggregator(self.ctx)
        self.scorer = DemandScorer(self.ctx)
        self.detour_engine = DetourCostEngine(self.ctx)
        self.feasibility_engine = FeasibilityEngine(self.ctx, self.detour_engine)
        self.optimizer = RouteOptimizer(self.ctx, self.detour_engine)
        self.notifier = NotificationAndLearningService(self.ctx)

    def process_live_batch(
        self,
        raw_requests: List[Dict[str, Any]],
        merge_feeders: bool = False,
        max_candidates_per_cluster: int = 120,
    ) -> Dict[str, Any]:
        validated: List[ValidatedRequest] = []
        rejected: List[ValidatedRequest] = []

        for idx, raw in enumerate(raw_requests, start=1):
            res = self.validator.validate(
                request_id=raw.get("request_id", f"LIVE_REQ_{idx:04d}"),
                source_stop=raw["source_stop"],
                destination_stop=raw["destination_stop"],
                number_of_passengers=raw["number_of_passengers"],
                preferred_detour_time=raw["preferred_detour_time"],
                day_of_week=raw.get("day_of_week", "Tuesday"),
                request_time=raw.get("request_time"),
                requested_time_period=raw.get("requested_time_period"),
            )
            if res.status == "validated":
                validated.append(res)
            else:
                rejected.append(res)

        clusters = self.aggregator.aggregate(validated, merge_feeders=merge_feeders)
        evaluated: List[ClusterEvaluationBundle] = []

        for clu in clusters:
            self.scorer.score(clu)
            candidates = self.feasibility_engine.evaluate_cluster(
                clu, max_candidates=max_candidates_per_cluster
            )
            options = self.optimizer.recommend(clu, candidates)
            stage_1 = self.notifier.build_stage_1_notifications(clu, options[0])
            evaluated.append(
                ClusterEvaluationBundle(
                    cluster=clu,
                    candidates=candidates,
                    recommended_options=options,
                    stage_1_notifications=stage_1,
                )
            )

        return {
            "validated_requests": validated,
            "rejected_requests": rejected,
            "evaluated_clusters": evaluated,
        }

    def apply_operator_decision(
        self,
        bundle: ClusterEvaluationBundle,
        action: str,
        option_index: int = 0,
        operator_reason: str = "",
    ) -> OperatorDecisionRecord:
        chosen = bundle.recommended_options[option_index]
        return self.notifier.record_operator_decision(
            cluster=bundle.cluster,
            chosen_option=chosen,
            action=action,
            operator_reason=operator_reason,
        )
