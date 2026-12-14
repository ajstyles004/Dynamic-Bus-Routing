"""
Shared feature engineering utilities for all 5 ML models in the hybrid DRT pipeline.

Uses pure operational inputs at prediction time (no target leakage from
downstream formulas or acceptance/rejection text fields).
"""

from __future__ import annotations

import pandas as pd


def count_destinations(breakdown: object) -> int:
    """Count distinct destination legs encoded in `destination_breakdown`."""
    if pd.isna(breakdown) or not str(breakdown).strip():
        return 1
    return len([p for p in str(breakdown).split(";") if p.strip()])


def build_demand_features(clusters_df: pd.DataFrame) -> pd.DataFrame:
    """Engineer model features for the Demand Scoring Model."""
    df = clusters_df.copy()
    df["esplanade_hub_flag"] = (
        (df["source_stop_id"] == "bus_esplanade")
        | (df["destination_stop_id"] == "bus_esplanade")
    ).astype(int)
    df["unique_dest_count"] = df["destination_breakdown"].apply(count_destinations)
    df["pax_per_request_ratio"] = (
        df["total_passengers"] / df["request_count"].clip(lower=1)
    ).round(3)

    feature_cols = [
        "total_passengers",
        "request_count",
        "office_time_flag",
        "historical_demand_freq",
        "esplanade_hub_flag",
        "unique_dest_count",
        "pax_per_request_ratio",
        "cluster_time_window",
        "day_type",
        "requested_time_period",
    ]
    return df[feature_cols]


def build_feasibility_features(
    feas_df: pd.DataFrame,
    clusters_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Engineer leak-free operational features for the Feasibility Prediction Model.
    Excludes `feasibility_score`, `capacity_fit`, and reason strings.
    """
    merged = feas_df.merge(
        clusters_df[
            [
                "cluster_id",
                "total_passengers",
                "request_count",
                "office_time_flag",
                "demand_score",
            ]
        ],
        on="cluster_id",
        how="left",
    )
    merged["seat_margin"] = (
        merged["available_seats_estimate"] - merged["total_passengers"]
    )
    feature_cols = [
        "route_compatible",
        "stop_order_valid",
        "expected_occupancy_percent",
        "available_seats_estimate",
        "buses_needed_estimate",
        "estimated_wait_time_min",
        "estimated_detour_distance_km",
        "estimated_detour_time_min",
        "total_passengers",
        "office_time_flag",
        "demand_score",
        "seat_margin",
    ]
    return merged[feature_cols]


def build_detour_features(
    detour_df: pd.DataFrame,
    feas_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Engineer pre-cost operational features for Detour Cost Regression and Impact Classification.
    Excludes `occupancy_penalty` and `delay_penalty` to test genuine predictive generalization.
    """
    merged = detour_df.merge(
        feas_df[["feasibility_id", "expected_occupancy_percent", "available_seats_estimate"]],
        on="feasibility_id",
        how="left",
    )
    merged["detour_distance_ratio"] = (
        merged["extra_distance_km"] / merged["original_route_length_km"].clip(lower=1.0)
    ).round(4)
    merged["detour_time_ratio"] = (
        merged["extra_time_min"] / merged["original_route_time_min"].clip(lower=1.0)
    ).round(4)

    feature_cols = [
        "original_route_length_km",
        "original_route_time_min",
        "added_stops_count",
        "extra_distance_km",
        "extra_time_min",
        "expected_occupancy_percent",
        "available_seats_estimate",
        "detour_distance_ratio",
        "detour_time_ratio",
    ]
    return merged[feature_cols]


def build_ranker_features(
    decisions_df: pd.DataFrame,
    feas_df: pd.DataFrame,
    detour_df: pd.DataFrame,
    clusters_df: pd.DataFrame,
) -> pd.DataFrame:
    """Engineer features for Operator-Acceptance Candidate Ranking."""
    m = (
        decisions_df.merge(feas_df, on=["feasibility_id", "cluster_id"], how="left")
        .merge(
            detour_df[
                [
                    "feasibility_id",
                    "detour_cost_score",
                    "extra_distance_km",
                    "extra_time_min",
                    "impact_level",
                ]
            ],
            on="feasibility_id",
            how="left",
        )
        .merge(
            clusters_df[
                [
                    "cluster_id",
                    "total_passengers",
                    "office_time_flag",
                    "demand_score",
                    "historical_demand_freq",
                ]
            ],
            on="cluster_id",
            how="left",
        )
    )
    m["seat_margin"] = m["available_seats_estimate"] - m["total_passengers"]
    feature_cols = [
        "feasibility_score",
        "expected_occupancy_percent",
        "available_seats_estimate",
        "buses_needed_estimate",
        "estimated_wait_time_min",
        "detour_cost_score",
        "extra_distance_km",
        "extra_time_min",
        "total_passengers",
        "office_time_flag",
        "demand_score",
        "historical_demand_freq",
        "seat_margin",
        "impact_level",
    ]
    return m[feature_cols]
