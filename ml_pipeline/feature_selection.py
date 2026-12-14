"""
Quantitative Feature Selection Pipeline.

Applies:
1. VarianceThreshold pruning (removes constant/near-constant features).
2. Multicollinearity pruning (drops redundant numeric features with |r| > 0.96,
   retaining the feature with stronger target mutual information).
3. Combined Mutual Information + RandomForest Importance ranking to select
   the final feature subset for each of the 4 model groups:
   - demand_scoring
   - feasibility_prediction
   - detour_and_impact
   - operator_acceptance_ranker

Outputs `artifacts/v1/feature_selection_report.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif, mutual_info_regression
from sklearn.preprocessing import LabelEncoder

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from ml_pipeline.data_preprocessing import PreprocessedDatasets, load_and_preprocess_all

ARTIFACT_DIR = BASE_DIR / "artifacts" / "v1"

DEMAND_CANDIDATE_COLS = [
    "total_passengers",
    "request_count",
    "office_time_flag",
    "historical_demand_freq",
    "req_mean_pax",
    "req_max_pax",
    "req_alias_ratio",
    "req_mean_hour",
    "hist_prior_acceptance_rate",
    "hist_avg_detour_cost",
    "hist_corridor_freq",
    "esplanade_hub_flag",
    "unique_dest_count",
    "pax_per_request_ratio",
    "survey_willingness_rate",
    "survey_crowding_rate",
    "cluster_time_window",
    "day_type",
    "requested_time_period",
]

FEASIBILITY_CANDIDATE_COLS = [
    "route_compatible",
    "stop_order_valid",
    "expected_occupancy_percent",
    "available_seats_estimate",
    "buses_needed_estimate",
    "estimated_wait_time_min",
    "estimated_detour_distance_km",
    "estimated_detour_time_min",
    "total_passengers",
    "request_count",
    "office_time_flag",
    "demand_score",
    "esplanade_hub_flag",
    "hist_prior_acceptance_rate",
    "survey_willingness_rate",
    "total_capacity",
    "seating_capacity",
    "headway_min_peak",
    "estimated_route_length_km",
    "estimated_route_time_min",
    "route_avg_seg_km",
    "route_max_seg_km",
    "route_avg_seg_min",
    "slot_avail_cap_factor",
    "seat_margin",
    "occupancy_headroom_ratio",
    "route_type",
    "corridor_zone",
]

DETOUR_CANDIDATE_COLS = [
    "original_route_length_km",
    "original_route_time_min",
    "added_stops_count",
    "extra_distance_km",
    "extra_time_min",
    "expected_occupancy_percent",
    "available_seats_estimate",
    "estimated_wait_time_min",
    "total_capacity",
    "headway_min_peak",
    "route_avg_seg_km",
    "route_avg_seg_min",
    "detour_distance_ratio",
    "detour_time_ratio",
    "route_type",
]

RANKER_CANDIDATE_COLS = [
    "feasibility_score",
    "expected_occupancy_percent",
    "available_seats_estimate",
    "buses_needed_estimate",
    "estimated_wait_time_min",
    "total_capacity",
    "headway_min_peak",
    "seat_margin",
    "occupancy_headroom_ratio",
    "esplanade_hub_flag",
    "hist_prior_acceptance_rate",
    "survey_willingness_rate",
    "total_passengers",
    "office_time_flag",
    "demand_score",
    "detour_cost_score",
    "extra_distance_km",
    "extra_time_min",
    "historical_demand_freq",
    "route_type",
    "impact_level",
]


def select_features_for_task(
    df: pd.DataFrame,
    candidate_cols: List[str],
    y: np.ndarray,
    is_classification: bool,
    min_combined_score: float = 0.02,
    corr_threshold: float = 0.96,
) -> Dict:
    X = df[candidate_cols].copy()
    cat_cols = [c for c in X.columns if X[c].dtype == "object"]
    num_cols = [c for c in X.columns if c not in cat_cols]

    # Encode categoricals temporarily for MI & tree importance scoring
    X_enc = X.copy()
    for c in cat_cols:
        X_enc[c] = LabelEncoder().fit_transform(X_enc[c].astype(str))
    X_enc = X_enc.fillna(0.0)

    dropped: Dict[str, str] = {}

    # 1. Variance Threshold on numeric columns
    if num_cols:
        vt = VarianceThreshold(threshold=1e-4)
        vt.fit(X_enc[num_cols])
        for col, keep in zip(num_cols, vt.get_support()):
            if not keep:
                dropped[col] = "Zero/near-zero variance (< 1e-4)"

    active_cols = [c for c in candidate_cols if c not in dropped]

    # 2. Mutual Information + Tree Importance
    if is_classification:
        mi = mutual_info_classif(X_enc[active_cols], y, random_state=42)
        rf = RandomForestClassifier(n_estimators=160, random_state=42)
    else:
        mi = mutual_info_regression(X_enc[active_cols], y, random_state=42)
        rf = RandomForestRegressor(n_estimators=160, random_state=42)

    rf.fit(X_enc[active_cols], y)
    imp = rf.feature_importances_

    mi_norm = mi / max(float(mi.max()), 1e-9)
    imp_norm = imp / max(float(imp.max()), 1e-9)
    combined = 0.5 * mi_norm + 0.5 * imp_norm

    scores_map = {
        col: {
            "mutual_info": round(float(m), 4),
            "tree_importance": round(float(t), 4),
            "combined_score": round(float(cb), 4),
        }
        for col, m, t, cb in zip(active_cols, mi, imp, combined)
    }

    # 3. Multicollinearity pruning among active numeric features (|r| > corr_threshold)
    active_num = [c for c in active_cols if c in num_cols]
    if len(active_num) >= 2:
        corr = X_enc[active_num].corr().abs()
        for i in range(len(active_num)):
            ci = active_num[i]
            if ci in dropped:
                continue
            for j in range(i + 1, len(active_num)):
                cj = active_num[j]
                if cj in dropped:
                    continue
                if corr.loc[ci, cj] > corr_threshold:
                    # Drop whichever has lower combined score
                    if scores_map[ci]["combined_score"] >= scores_map[cj]["combined_score"]:
                        dropped[cj] = f"High collinearity with {ci} (|r|={corr.loc[ci, cj]:.3f})"
                    else:
                        dropped[ci] = f"High collinearity with {cj} (|r|={corr.loc[ci, cj]:.3f})"
                        break

    # 4. Low-importance pruning
    selected = []
    for col in active_cols:
        if col in dropped:
            continue
        if scores_map[col]["combined_score"] < min_combined_score:
            dropped[col] = f"Low combined MI+Tree score ({scores_map[col]['combined_score']:.4f} < {min_combined_score})"
        else:
            selected.append(col)

    ranked_selected = sorted(
        selected, key=lambda c: scores_map[c]["combined_score"], reverse=True
    )

    return {
        "candidate_count": len(candidate_cols),
        "selected_count": len(ranked_selected),
        "selected_features": ranked_selected,
        "dropped_features": dropped,
        "feature_scores": {c: scores_map[c] for c in ranked_selected},
    }


def run_feature_selection(prep: PreprocessedDatasets | None = None) -> Dict:
    if prep is None:
        prep = load_and_preprocess_all()

    report: Dict[str, Dict] = {}

    report["demand_scoring"] = select_features_for_task(
        prep.demand_df,
        DEMAND_CANDIDATE_COLS,
        prep.demand_df["demand_score"].values,
        is_classification=False,
        min_combined_score=0.02,
    )

    y_fea = (prep.feasibility_df["feasible_or_not"] == "Feasible").astype(int).values
    report["feasibility_prediction"] = select_features_for_task(
        prep.feasibility_df,
        FEASIBILITY_CANDIDATE_COLS,
        y_fea,
        is_classification=True,
        min_combined_score=0.02,
    )

    report["detour_and_impact"] = select_features_for_task(
        prep.detour_df,
        DETOUR_CANDIDATE_COLS,
        prep.detour_df["detour_cost_score"].values,
        is_classification=False,
        min_combined_score=0.015,
    )

    y_rnk = (
        prep.ranker_df["operator_approved_or_rejected"]
        .str.contains("Approved", na=False)
        .astype(int)
        .values
    )
    report["operator_acceptance_ranker"] = select_features_for_task(
        prep.ranker_df,
        RANKER_CANDIDATE_COLS,
        y_rnk,
        is_classification=True,
        min_combined_score=0.02,
    )

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ARTIFACT_DIR / "feature_selection_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    res = run_feature_selection()
    print(json.dumps(res, indent=2))
