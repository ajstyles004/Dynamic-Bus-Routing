"""
Module 2: Multi-Destination Demand Aggregation & Clustering.

Groups validated requests by `(source_stop_id, time_window, day_type)` and
optionally merges spatially proximate feeder stops (within ~1.3 km via DBSCAN)
when `merge_feeders=True`, producing `DemandCluster` records with exact
`destination_breakdown`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

from engine.data_loader import TransitContext
from engine.validator import ValidatedRequest


@dataclass
class DemandCluster:
    cluster_id: str
    source_area: str
    source_stop_id: str
    destination_area: str
    destination_stop_id: str
    destination_breakdown: str
    destination_counts: Dict[str, int]
    total_passengers: int
    request_count: int
    cluster_time_window: str
    preferred_detour_time: str
    requested_time_period: str
    day_type: str
    day_of_week: str
    office_time_flag: int
    historical_demand_freq: int = 0
    req_mean_pax: float = 1.0
    req_max_pax: int = 1
    req_mean_hour: float = 14.0
    hist_prior_acceptance_rate: float = 0.65
    hist_avg_detour_cost: float = 1.8
    hist_corridor_freq: float = 30.0
    demand_score: float = 0.0
    priority_label: str = "Medium"
    member_request_ids: List[str] = field(default_factory=list)


class DemandAggregator:
    """Aggregates validated passenger requests into multi-destination demand clusters."""

    def __init__(self, ctx: TransitContext) -> None:
        self.ctx = ctx
        self._counter = 1

    def aggregate(
        self,
        requests: List[ValidatedRequest],
        merge_feeders: bool = False,
    ) -> List[DemandCluster]:
        valid = [r for r in requests if r.status == "validated"]
        if not valid:
            return []

        if merge_feeders and len(valid) >= 2:
            group_keys = self._assign_dbscan_feeder_groups(valid)
        else:
            group_keys = [
                f"{r.source_stop_id}__{r.time_window}__{r.day_type}__{r.office_time_flag}"
                for r in valid
            ]

        buckets: Dict[str, List[ValidatedRequest]] = {}
        for r, gkey in zip(valid, group_keys):
            buckets.setdefault(gkey, []).append(r)

        clusters: List[DemandCluster] = []
        for grp_reqs in buckets.values():
            cid = f"LIVE_CLU_{self._counter:04d}"
            self._counter += 1

            # Dominant source stop by passenger count (keeps Esplanade hub anchor when tied)
            src_counts: Dict[str, int] = {}
            dest_counts: Dict[str, int] = {}
            for r in grp_reqs:
                src_counts[r.source_stop_id] = src_counts.get(r.source_stop_id, 0) + r.number_of_passengers
                dest_counts[r.destination_stop_id] = dest_counts.get(r.destination_stop_id, 0) + r.number_of_passengers

            if "bus_esplanade" in src_counts and src_counts["bus_esplanade"] >= max(src_counts.values()) * 0.5:
                primary_src_sid = "bus_esplanade"
            else:
                primary_src_sid = max(src_counts.items(), key=lambda kv: kv[1])[0]

            primary_dst_sid = max(dest_counts.items(), key=lambda kv: kv[1])[0]
            primary_src_name = str(self.ctx.stops_by_id[primary_src_sid]["stop_name"])
            primary_dst_name = str(self.ctx.stops_by_id[primary_dst_sid]["stop_name"])

            breakdown_parts = [
                f"{self.ctx.stops_by_id[dsid]['stop_name']} ({cnt})"
                for dsid, cnt in sorted(dest_counts.items(), key=lambda kv: -kv[1])
            ]
            rep = grp_reqs[0]

            # Look up historical corridor frequency & prior acceptance rate across destination legs
            hist_freqs = []
            od_priors = []
            for dsid in dest_counts:
                h = self.ctx.hist_lookup.get((primary_src_sid, dsid, rep.time_window, rep.day_of_week))
                if h:
                    hist_freqs.append(int(h["request_frequency"]))
                od_p = self.ctx.hist_od_priors.get((primary_src_sid, dsid))
                if od_p:
                    od_priors.append(od_p)
            hist_freq = max(hist_freqs) if hist_freqs else (65 if rep.office_time_flag else 30)

            pax_list = [r.number_of_passengers for r in grp_reqs]
            hrs = [int(r.preferred_detour_time.split(":")[0]) for r in grp_reqs]
            prior_acc = (
                float(np.mean([p["hist_prior_acceptance_rate"] for p in od_priors]))
                if od_priors
                else self.ctx.global_acc_rate
            )
            prior_cost = (
                float(np.mean([p["hist_avg_detour_cost"] for p in od_priors]))
                if od_priors
                else self.ctx.global_detour_cost
            )
            corridor_freq = (
                float(np.mean([p["hist_corridor_freq"] for p in od_priors]))
                if od_priors
                else float(hist_freq)
            )

            clusters.append(
                DemandCluster(
                    cluster_id=cid,
                    source_area=primary_src_name,
                    source_stop_id=primary_src_sid,
                    destination_area=primary_dst_name,
                    destination_stop_id=primary_dst_sid,
                    destination_breakdown="; ".join(breakdown_parts),
                    destination_counts=dest_counts,
                    total_passengers=sum(pax_list),
                    request_count=len(grp_reqs),
                    cluster_time_window=rep.time_window,
                    preferred_detour_time=rep.preferred_detour_time,
                    requested_time_period=rep.requested_time_period,
                    day_type=rep.day_type,
                    day_of_week=rep.day_of_week,
                    office_time_flag=rep.office_time_flag,
                    historical_demand_freq=hist_freq,
                    req_mean_pax=round(float(np.mean(pax_list)), 3),
                    req_max_pax=max(pax_list),
                    req_mean_hour=round(float(np.mean(hrs)), 2),
                    hist_prior_acceptance_rate=round(prior_acc, 3),
                    hist_avg_detour_cost=round(prior_cost, 3),
                    hist_corridor_freq=round(corridor_freq, 2),
                    member_request_ids=[r.request_id for r in grp_reqs],
                )
            )
        return clusters

    def _assign_dbscan_feeder_groups(self, valid: List[ValidatedRequest]) -> List[str]:
        """Use spatial-temporal DBSCAN for geocoded pickups within the same day/office period."""
        coords = []
        valid_indices = []
        for idx, r in enumerate(valid):
            info = self.ctx.stops_by_id.get(r.source_stop_id, {})
            lat, lon = info.get("lat"), info.get("lon")
            if pd.notna(lat) and pd.notna(lon):
                hh, mm = map(int, r.preferred_detour_time.split(":"))
                t_scaled = (hh * 60 + mm) / 60.0 * 0.01
                coords.append([float(lat), float(lon), t_scaled])
                valid_indices.append(idx)

        keys = [
            f"{r.source_stop_id}__{r.time_window}__{r.day_type}__{r.office_time_flag}"
            for r in valid
        ]
        if len(coords) >= 2:
            labels = DBSCAN(eps=0.015, min_samples=2).fit_predict(np.array(coords))
            for pos, lbl in zip(valid_indices, labels):
                if lbl >= 0:
                    r = valid[pos]
                    keys[pos] = f"DBSCAN_{lbl}__{r.day_type}__{r.office_time_flag}"
        return keys
