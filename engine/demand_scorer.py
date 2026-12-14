"""
Module 3: Demand Scoring Model inference wrapper.

Scores aggregated demand clusters using the trained `demand_scorer.joblib`
model on the exact feature-selected columns from `selected_features.json`.
"""

from __future__ import annotations

import pandas as pd

from engine.clustering import DemandCluster
from engine.data_loader import TransitContext


class DemandScorer:
    """Predicts continuous demand strength and consistent priority class (Low/Medium/High)."""

    def __init__(self, ctx: TransitContext) -> None:
        self.ctx = ctx

    def score(self, cluster: DemandCluster) -> DemandCluster:
        row_full = {
            "total_passengers": cluster.total_passengers,
            "office_time_flag": cluster.office_time_flag,
            "requested_time_period": cluster.requested_time_period,
            "req_max_pax": cluster.req_max_pax,
            "request_count": cluster.request_count,
            "historical_demand_freq": cluster.historical_demand_freq,
            "req_mean_pax": cluster.req_mean_pax,
            "req_mean_hour": cluster.req_mean_hour,
            "cluster_time_window": cluster.cluster_time_window,
            "hist_corridor_freq": cluster.hist_corridor_freq,
            "hist_avg_detour_cost": cluster.hist_avg_detour_cost,
            "hist_prior_acceptance_rate": cluster.hist_prior_acceptance_rate,
            "unique_dest_count": max(1, len(cluster.destination_counts)),
            "pax_per_request_ratio": round(cluster.total_passengers / max(1, cluster.request_count), 3),
            "esplanade_hub_flag": int(cluster.source_stop_id == "bus_esplanade" or "bus_esplanade" in cluster.destination_counts),
            "req_alias_ratio": 0.0,
            "day_type": cluster.day_type,
        }
        sel_cols = self.ctx.selected_features["demand_scoring"]
        X = pd.DataFrame([{c: row_full[c] for c in sel_cols}])
        pred_score = float(self.ctx.demand_scorer.predict(X)[0])
        pred_score = round(min(0.99, max(0.10, pred_score)), 3)

        if pred_score >= 0.65:
            pred_label = "High"
        elif pred_score >= 0.40:
            pred_label = "Medium"
        else:
            pred_label = "Low"

        cluster.demand_score = pred_score
        cluster.priority_label = pred_label
        return cluster
