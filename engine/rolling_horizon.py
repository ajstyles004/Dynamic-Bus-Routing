"""
Rolling Horizon Optimization Manager.

Continuously re-evaluates un-dispatched passenger requests within a moving
time horizon (default 30 minutes). When additional passenger demand arrives before
the operator finalizes a decision, the existing cluster is re-aggregated, scored,
checked for feasibility, and re-ranked automatically.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional, Set

from engine.pipeline import ClusterEvaluationBundle, TransitDecisionPipeline
from engine.validator import ValidatedRequest


class RollingHorizonManager:
    """Maintains a moving time window of pending requests and re-optimizes recommendations."""

    def __init__(
        self,
        pipeline: TransitDecisionPipeline,
        horizon_minutes: int = 30,
    ) -> None:
        self.pipeline = pipeline
        self.horizon_minutes = horizon_minutes
        self.pending_requests: Dict[str, ValidatedRequest] = {}
        self.decided_request_ids: Set[str] = set()
        self.active_recommendations: Dict[str, ClusterEvaluationBundle] = {}
        self.evaluation_history: List[Dict[str, Any]] = []

    @staticmethod
    def _to_minutes(hhmm: str) -> int:
        hh, mm = map(int, hhmm.split(":"))
        return hh * 60 + mm

    def submit_and_reoptimize(
        self,
        new_raw_requests: List[Dict[str, Any]],
        current_time_hhmm: str,
        merge_feeders: bool = False,
    ) -> Dict[str, Any]:
        """
        Ingest new live requests, prune expired/decided requests outside the
        rolling horizon `[current_time, current_time + horizon_minutes]`, and
        re-evaluate all active pending clusters.
        """
        now_min = self._to_minutes(current_time_hhmm)
        rejected_now: List[ValidatedRequest] = []
        accepted_now: List[ValidatedRequest] = []

        for idx, raw in enumerate(new_raw_requests, start=1):
            req_id = raw.get(
                "request_id",
                f"RH_REQ_{len(self.pending_requests) + len(self.decided_request_ids) + idx:04d}",
            )
            res = self.pipeline.validator.validate(
                request_id=req_id,
                source_stop=raw["source_stop"],
                destination_stop=raw["destination_stop"],
                number_of_passengers=raw["number_of_passengers"],
                preferred_detour_time=raw["preferred_detour_time"],
                day_of_week=raw.get("day_of_week", "Tuesday"),
                request_time=raw.get("request_time"),
                requested_time_period=raw.get("requested_time_period"),
            )
            if res.status == "validated":
                self.pending_requests[res.request_id] = res
                accepted_now.append(res)
            else:
                rejected_now.append(res)

        # Keep only requests not yet decided and within [now_min - 5, now_min + horizon_minutes]
        active_list: List[ValidatedRequest] = []
        expired_ids: List[str] = []
        for rid, req in self.pending_requests.items():
            if rid in self.decided_request_ids:
                continue
            pref_min = self._to_minutes(req.preferred_detour_time)
            if now_min - 5 <= pref_min <= now_min + self.horizon_minutes:
                active_list.append(req)
            elif pref_min < now_min - 5:
                expired_ids.append(rid)

        for eid in expired_ids:
            self.pending_requests.pop(eid, None)

        clusters = self.pipeline.aggregator.aggregate(active_list, merge_feeders=merge_feeders)
        self.active_recommendations.clear()
        bundles: List[ClusterEvaluationBundle] = []

        for clu in clusters:
            self.pipeline.scorer.score(clu)
            cands = self.pipeline.feasibility_engine.evaluate_cluster(clu, max_candidates=120)
            opts = self.pipeline.optimizer.recommend(clu, cands)
            s1 = self.pipeline.notifier.build_stage_1_notifications(clu, opts[0])
            bundle = ClusterEvaluationBundle(
                cluster=clu,
                candidates=cands,
                recommended_options=opts,
                stage_1_notifications=s1,
                contacted_at_hhmm=current_time_hhmm,
            )
            self.active_recommendations[clu.cluster_id] = bundle
            bundles.append(bundle)

        self.evaluation_history.append(
            {
                "evaluated_at_hhmm": current_time_hhmm,
                "active_requests": len(active_list),
                "active_clusters": len(bundles),
                "expired_requests": len(expired_ids),
            }
        )

        return {
            "accepted_now": accepted_now,
            "rejected_now": rejected_now,
            "expired_count": len(expired_ids),
            "active_bundles": bundles,
        }

    def finalize_cluster_decision(
        self,
        cluster_id: str,
        action: str,
        option_index: int = 0,
        operator_reason: str = "",
    ):
        """Record operator decision for an active cluster and mark its requests decided."""
        bundle = self.active_recommendations[cluster_id]
        rec = self.pipeline.apply_operator_decision(
            bundle=bundle,
            action=action,
            option_index=option_index,
            operator_reason=operator_reason,
        )
        for rid in bundle.cluster.member_request_ids:
            self.decided_request_ids.add(rid)
            self.pending_requests.pop(rid, None)
        self.active_recommendations.pop(cluster_id, None)
        return rec

    def check_operator_sla_timeouts(
        self,
        current_time_hhmm: str,
        sla_minutes: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Escalate pending recommendations whose primary operator missed the SLA window
        to the next highest-ranked fallback route option.
        """
        now_min = self._to_minutes(current_time_hhmm)
        escalations: List[Dict[str, Any]] = []
        for cid, bundle in self.active_recommendations.items():
            ref_hhmm = bundle.contacted_at_hhmm or current_time_hhmm
            elapsed = now_min - self._to_minutes(ref_hhmm)
            nxt = bundle.active_option_index + 1
            if elapsed >= sla_minutes and nxt < len(bundle.recommended_options):
                prev_opt = bundle.recommended_options[bundle.active_option_index]
                new_opt = bundle.recommended_options[nxt]
                bundle.active_option_index = nxt
                bundle.sla_escalations += 1
                bundle.contacted_at_hhmm = current_time_hhmm
                s1 = self.pipeline.notifier.build_stage_1_notifications(bundle.cluster, new_opt)
                s1["passenger_message"] = (
                    f"[SLA Escalation -> Fallback Option #{nxt + 1}] {s1['passenger_message']}"
                )
                s1["operator_message"] = (
                    f"[SLA Timeout after {elapsed}m on {prev_opt.allocation_summary}] {s1['operator_message']}"
                )
                bundle.stage_1_notifications = s1
                escalations.append(
                    {
                        "cluster_id": cid,
                        "elapsed_min": elapsed,
                        "previous_option": prev_opt.allocation_summary,
                        "escalated_to_index": nxt,
                        "escalated_to_option": new_opt.allocation_summary,
                        "stage_1_notifications": s1,
                    }
                )
        return escalations
