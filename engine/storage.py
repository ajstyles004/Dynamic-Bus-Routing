"""
SQLite Relational Database Persistence Layer (13 Core Schema Tables).

Provides full relational persistence matching `PROJECT_IMPLEMENTATION_PLAN.md`
without requiring an external PostgreSQL server during testing & validation:
1. route_master                8. demand_clusters
2. stops                       9. feasibility_results
3. route_stops                10. detour_costs
4. stop_aliases               11. operator_decisions
5. stop_to_stop_segments      12. historical_demand
6. occupancy_profiles         13. commuter_survey_responses
7. requests
"""

from __future__ import annotations

from datetime import datetime
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from engine.clustering import DemandCluster
from engine.notifications import OperatorDecisionRecord
from engine.pipeline import ClusterEvaluationBundle
from engine.validator import ValidatedRequest

BASE_DIR = Path(__file__).resolve().parent.parent


class TransitDatabase:
    """SQLite persistence manager for the 13-table DRT schema."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        ddl = """
        CREATE TABLE IF NOT EXISTS route_master (
            route_id TEXT PRIMARY KEY,
            route_name TEXT,
            mode TEXT,
            operator TEXT,
            origin TEXT,
            destination TEXT,
            route_type TEXT,
            corridor_zone TEXT,
            total_capacity INTEGER,
            seating_capacity INTEGER,
            estimated_route_length_km REAL,
            estimated_route_time_min REAL
        );

        CREATE TABLE IF NOT EXISTS stops (
            stop_id TEXT PRIMARY KEY,
            stop_name TEXT NOT NULL,
            lat REAL,
            lon REAL,
            coord_confidence TEXT
        );

        CREATE TABLE IF NOT EXISTS route_stops (
            route_stop_id INTEGER PRIMARY KEY AUTOINCREMENT,
            route_id TEXT NOT NULL,
            direction INTEGER NOT NULL,
            seq INTEGER NOT NULL,
            stop_id TEXT NOT NULL,
            travel_min_from_start REAL,
            dist_km_from_prev REAL,
            dist_km_from_start REAL,
            osrm_drive_min_from_start REAL,
            distance_source TEXT
        );

        CREATE TABLE IF NOT EXISTS stop_aliases (
            alias_id INTEGER PRIMARY KEY AUTOINCREMENT,
            stop_name TEXT NOT NULL,
            alias TEXT NOT NULL,
            reason TEXT
        );

        CREATE TABLE IF NOT EXISTS stop_to_stop_segments (
            segment_id TEXT PRIMARY KEY,
            route_id TEXT NOT NULL,
            direction INTEGER,
            seq_from INTEGER,
            seq_to INTEGER,
            from_stop_id TEXT NOT NULL,
            from_stop_name TEXT,
            to_stop_id TEXT NOT NULL,
            to_stop_name TEXT,
            segment_distance_km REAL,
            segment_travel_time_min REAL,
            distance_source TEXT
        );

        CREATE TABLE IF NOT EXISTS occupancy_profiles (
            profile_id TEXT PRIMARY KEY,
            route_id TEXT NOT NULL,
            route_name TEXT,
            route_type TEXT,
            corridor_zone TEXT,
            time_slot TEXT,
            day_type TEXT,
            occupancy_profile TEXT,
            expected_occupancy_percent INTEGER,
            office_time_flag INTEGER,
            normal_time_flag INTEGER,
            available_capacity_factor REAL
        );

        CREATE TABLE IF NOT EXISTS demand_clusters (
            cluster_id TEXT PRIMARY KEY,
            source_area TEXT,
            source_stop_id TEXT,
            destination_area TEXT,
            destination_stop_id TEXT,
            destination_breakdown TEXT,
            total_passengers INTEGER,
            request_count INTEGER,
            cluster_time_window TEXT,
            preferred_detour_time TEXT,
            requested_time_period TEXT,
            day_type TEXT,
            office_time_flag INTEGER,
            historical_demand_freq INTEGER,
            demand_score REAL,
            priority_label TEXT,
            cluster_status TEXT
        );

        CREATE TABLE IF NOT EXISTS requests (
            request_id TEXT PRIMARY KEY,
            source_stop TEXT,
            source_stop_id TEXT,
            destination_stop TEXT,
            destination_stop_id TEXT,
            number_of_passengers INTEGER,
            request_time TEXT,
            preferred_detour_time TEXT,
            requested_time_period TEXT,
            time_window TEXT,
            trip_type TEXT,
            office_time_flag INTEGER,
            day_of_week TEXT,
            day_type TEXT,
            request_status TEXT,
            cluster_id TEXT
        );

        CREATE TABLE IF NOT EXISTS feasibility_results (
            feasibility_id TEXT PRIMARY KEY,
            cluster_id TEXT NOT NULL,
            route_id TEXT NOT NULL,
            route_name TEXT,
            direction INTEGER,
            route_compatible INTEGER,
            stop_order_valid INTEGER,
            expected_occupancy_percent INTEGER,
            available_seats_estimate INTEGER,
            buses_needed_estimate INTEGER,
            capacity_fit INTEGER,
            time_fit INTEGER,
            occupancy_fit REAL,
            feasibility_score REAL,
            feasible_or_not TEXT,
            acceptance_reason TEXT,
            rejection_reason TEXT,
            estimated_wait_time_min REAL,
            estimated_detour_distance_km REAL,
            estimated_detour_time_min REAL,
            notification_stage_1 TEXT
        );

        CREATE TABLE IF NOT EXISTS detour_costs (
            detour_id TEXT PRIMARY KEY,
            feasibility_id TEXT NOT NULL,
            cluster_id TEXT NOT NULL,
            route_id TEXT NOT NULL,
            original_route_length_km REAL,
            modified_route_length_km REAL,
            original_route_time_min REAL,
            modified_route_time_min REAL,
            added_stops_count INTEGER,
            extra_distance_km REAL,
            extra_time_min REAL,
            occupancy_penalty REAL,
            delay_penalty REAL,
            detour_cost_score REAL,
            impact_level TEXT
        );

        CREATE TABLE IF NOT EXISTS operator_decisions (
            decision_id TEXT PRIMARY KEY,
            recommendation_id TEXT,
            cluster_id TEXT NOT NULL,
            feasibility_id TEXT,
            suggested_route_id TEXT,
            recommended_rank INTEGER,
            operator_approved_or_rejected TEXT,
            final_allocated_bus_route TEXT,
            secondary_allocated_route TEXT,
            number_of_buses_allocated INTEGER,
            allocation_summary TEXT,
            operator_reason TEXT,
            passenger_notification_message TEXT,
            decision_time TEXT,
            decision_latency_min REAL
        );

        CREATE TABLE IF NOT EXISTS historical_demand (
            history_id TEXT PRIMARY KEY,
            source_stop TEXT,
            source_stop_id TEXT,
            destination_stop TEXT,
            destination_stop_id TEXT,
            time_of_day TEXT,
            day_of_week TEXT,
            avg_passenger_count REAL,
            request_frequency INTEGER,
            repeated_demand_pattern TEXT,
            prior_acceptance_rate REAL,
            avg_detour_cost_score REAL,
            recommended_route_id TEXT
        );

        CREATE TABLE IF NOT EXISTS commuter_survey_responses (
            response_id TEXT PRIMARY KEY,
            bus_usage_frequency TEXT,
            primary_purpose TEXT,
            start_locality TEXT,
            destination_locality TEXT,
            bus_type_used TEXT,
            usual_route_number TEXT,
            would_use_diversion_service TEXT,
            reasonable_diversion_distance TEXT,
            max_extra_in_vehicle_time TEXT,
            acceptable_onboard_delay TEXT
        );

        CREATE TABLE IF NOT EXISTS notifications (
            notification_id INTEGER PRIMARY KEY AUTOINCREMENT,
            cluster_id TEXT NOT NULL,
            request_id TEXT,
            stage TEXT NOT NULL,
            recipient_role TEXT NOT NULL,
            message TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        """
        with self._connect() as conn:
            conn.executescript(ddl)

    def seed_from_csvs(self, base_dir: Path = BASE_DIR) -> Dict[str, int]:
        """Populate all 13 tables from workspace CSVs if currently empty."""
        data_dir = base_dir / "datasets"
        backbone_dir = base_dir / "backbone" if (base_dir / "backbone").exists() else base_dir
        with self._connect() as conn:
            existing = conn.execute("SELECT COUNT(*) FROM route_master").fetchone()[0]
            if existing > 0:
                return self.table_counts()

            routes = pd.read_csv(backbone_dir / "routes.csv")
            srp = pd.read_csv(data_dir / "static_route_capacity_profiles.csv")
            rm = routes[["route_id", "route_name", "mode", "operator", "origin", "destination"]].merge(
                srp[["route_id", "route_type", "corridor_zone", "total_capacity", "seating_capacity", "estimated_route_length_km", "estimated_route_time_min"]],
                on="route_id",
                how="left",
            )
            rm.to_sql("route_master", conn, if_exists="append", index=False)

            stops = pd.read_csv(backbone_dir / "stops.csv")[["stop_id", "stop_name", "lat", "lon", "coord_confidence"]]
            stops.to_sql("stops", conn, if_exists="append", index=False)

            rs = pd.read_csv(backbone_dir / "route_stops.csv")[
                ["route_id", "direction", "seq", "stop_id", "travel_min_from_start", "dist_km_from_prev", "dist_km_from_start", "osrm_drive_min_from_start", "distance_source"]
            ]
            rs.to_sql("route_stops", conn, if_exists="append", index=False)

            aliases = pd.read_csv(backbone_dir / "stop_aliases.csv")[["stop_name", "alias", "reason"]]
            aliases.to_sql("stop_aliases", conn, if_exists="append", index=False)

            pd.read_csv(data_dir / "stop_to_stop_segments.csv").to_sql("stop_to_stop_segments", conn, if_exists="append", index=False)
            occ = pd.read_csv(data_dir / "occupancy_profiles.csv")
            occ[[
                "profile_id", "route_id", "route_name", "route_type", "corridor_zone",
                "time_slot", "day_type", "occupancy_profile", "expected_occupancy_percent",
                "office_time_flag", "normal_time_flag", "available_capacity_factor",
            ]].to_sql("occupancy_profiles", conn, if_exists="append", index=False)

            pd.read_csv(data_dir / "demand_clusters.csv").to_sql("demand_clusters", conn, if_exists="append", index=False)
            pd.read_csv(data_dir / "passenger_requests.csv", keep_default_na=False).to_sql("requests", conn, if_exists="append", index=False)
            pd.read_csv(data_dir / "feasibility_results.csv", keep_default_na=False).to_sql("feasibility_results", conn, if_exists="append", index=False)
            pd.read_csv(data_dir / "detour_costs.csv").to_sql("detour_costs", conn, if_exists="append", index=False)
            pd.read_csv(data_dir / "operator_decisions.csv").to_sql("operator_decisions", conn, if_exists="append", index=False)
            pd.read_csv(data_dir / "historical_demand.csv").to_sql("historical_demand", conn, if_exists="append", index=False)

            sur = pd.read_csv(data_dir / "commuter_survey_responses.csv", keep_default_na=False)[
                [
                    "response_id", "bus_usage_frequency", "primary_purpose", "start_locality",
                    "destination_locality", "bus_type_used", "usual_route_number",
                    "would_use_diversion_service", "reasonable_diversion_distance",
                    "max_extra_in_vehicle_time", "acceptable_onboard_delay",
                ]
            ]
            sur.to_sql("commuter_survey_responses", conn, if_exists="append", index=False)

        return self.table_counts()

    def table_counts(self) -> Dict[str, int]:
        tables = [
            "route_master", "stops", "route_stops", "stop_aliases",
            "stop_to_stop_segments", "occupancy_profiles", "requests",
            "demand_clusters", "feasibility_results", "detour_costs",
            "operator_decisions", "historical_demand", "commuter_survey_responses",
        ]
        with self._connect() as conn:
            return {
                t: int(conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
                for t in tables
            }

    def save_request(self, req: ValidatedRequest, cluster_id: str = "") -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO requests (
                    request_id, source_stop, source_stop_id, destination_stop, destination_stop_id,
                    number_of_passengers, request_time, preferred_detour_time, requested_time_period,
                    time_window, trip_type, office_time_flag, day_of_week, day_type, request_status, cluster_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    req.request_id, req.source_stop_input, req.source_stop_id,
                    req.destination_stop_input, req.destination_stop_id, req.number_of_passengers,
                    req.request_time, req.preferred_detour_time, req.requested_time_period,
                    req.time_window, "Live Request", req.office_time_flag,
                    req.day_of_week, req.day_type, req.status, cluster_id,
                ),
            )

    def save_cluster_bundle(self, bundle: ClusterEvaluationBundle, status: str = "Pending Operator") -> None:
        c = bundle.cluster
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO demand_clusters (
                    cluster_id, source_area, source_stop_id, destination_area, destination_stop_id,
                    destination_breakdown, total_passengers, request_count, cluster_time_window,
                    preferred_detour_time, requested_time_period, day_type, office_time_flag,
                    historical_demand_freq, demand_score, priority_label, cluster_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    c.cluster_id, c.source_area, c.source_stop_id, c.destination_area,
                    c.destination_stop_id, c.destination_breakdown, c.total_passengers,
                    c.request_count, c.cluster_time_window, c.preferred_detour_time,
                    c.requested_time_period, c.day_type, c.office_time_flag,
                    c.historical_demand_freq, c.demand_score, c.priority_label, status,
                ),
            )
            for rid in c.member_request_ids:
                conn.execute(
                    "UPDATE requests SET cluster_id = ?, request_status = 'sent_to_operator' WHERE request_id = ?",
                    (c.cluster_id, rid),
                )
            for cand in bundle.candidates[:10]:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO feasibility_results (
                        feasibility_id, cluster_id, route_id, route_name, direction,
                        route_compatible, stop_order_valid, expected_occupancy_percent,
                        available_seats_estimate, buses_needed_estimate, capacity_fit,
                        time_fit, occupancy_fit, feasibility_score, feasible_or_not,
                        acceptance_reason, rejection_reason, estimated_wait_time_min,
                        estimated_detour_distance_km, estimated_detour_time_min, notification_stage_1
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cand.feasibility_id, cand.cluster_id, cand.route_id, cand.route_name,
                        cand.direction, cand.route_compatible, cand.stop_order_valid,
                        cand.expected_occupancy_percent, cand.available_seats_estimate,
                        cand.buses_needed_estimate, cand.capacity_fit, cand.time_fit,
                        cand.occupancy_fit, cand.feasibility_score, cand.feasible_or_not,
                        cand.acceptance_reason, cand.rejection_reason, cand.estimated_wait_time_min,
                        cand.detour.extra_distance_km, cand.detour.extra_time_min,
                        cand.notification_stage_1,
                    ),
                )
                det = cand.detour
                conn.execute(
                    """
                    INSERT OR REPLACE INTO detour_costs (
                        detour_id, feasibility_id, cluster_id, route_id,
                        original_route_length_km, modified_route_length_km,
                        original_route_time_min, modified_route_time_min,
                        added_stops_count, extra_distance_km, extra_time_min,
                        occupancy_penalty, delay_penalty, detour_cost_score, impact_level
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"DET_{cand.feasibility_id}", cand.feasibility_id, cand.cluster_id,
                        cand.route_id, det.original_route_length_km, det.modified_route_length_km,
                        det.original_route_time_min, det.modified_route_time_min,
                        det.added_stops_count, det.extra_distance_km, det.extra_time_min,
                        det.occupancy_penalty, det.delay_penalty, det.detour_cost_score,
                        det.impact_level,
                    ),
                )

            now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            for role, msg in [
                ("passenger", bundle.stage_1_notifications["passenger_message"]),
                ("operator", bundle.stage_1_notifications["operator_message"]),
            ]:
                self._insert_notification_if_new(
                    conn, c.cluster_id, "", "STAGE_1_FEASIBLE_CONTACT", role, msg, now_ts
                )

    @staticmethod
    def _insert_notification_if_new(
        conn: sqlite3.Connection,
        cluster_id: str,
        request_id: str,
        stage: str,
        recipient_role: str,
        message: str,
        created_at: str,
    ) -> None:
        exists = conn.execute(
            """
            SELECT 1 FROM notifications
            WHERE cluster_id = ? AND stage = ? AND recipient_role = ? AND message = ?
            LIMIT 1
            """,
            (cluster_id, stage, recipient_role, message),
        ).fetchone()
        if not exists:
            conn.execute(
                """
                INSERT INTO notifications (cluster_id, request_id, stage, recipient_role, message, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (cluster_id, request_id, stage, recipient_role, message, created_at),
            )

    def save_operator_decision(
        self,
        dec: OperatorDecisionRecord,
        feasibility_id: str,
        suggested_route_id: str,
        cluster: Optional[DemandCluster] = None,
        detour_cost_score: float = 0.0,
        stops_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> None:
        approved_flag = 1 if dec.action != "Rejected" else 0
        now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO operator_decisions (
                    decision_id, recommendation_id, cluster_id, feasibility_id,
                    suggested_route_id, recommended_rank, operator_approved_or_rejected,
                    final_allocated_bus_route, secondary_allocated_route,
                    number_of_buses_allocated, allocation_summary, operator_reason,
                    passenger_notification_message, decision_time, decision_latency_min
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dec.decision_id, f"REC_{dec.decision_id}", dec.cluster_id,
                    feasibility_id, suggested_route_id, 1, dec.action,
                    dec.final_primary_route_id, dec.final_secondary_route_id,
                    dec.buses_allocated, dec.allocation_summary, dec.operator_reason,
                    dec.stage_2_passenger_message, dec.decision_time, 1.5,
                ),
            )
            conn.execute(
                "UPDATE demand_clusters SET cluster_status = 'Evaluated' WHERE cluster_id = ?",
                (dec.cluster_id,),
            )
            stage2_tag = "STAGE_2_ALLOTTED" if approved_flag else "STAGE_2_DECLINED"
            self._insert_notification_if_new(
                conn, dec.cluster_id, "", stage2_tag, "passenger",
                dec.stage_2_passenger_message, now_ts,
            )

            # Persist adaptive EMA update into SQLite historical_demand table
            if cluster is not None:
                for dsid, pax in cluster.destination_counts.items():
                    row = conn.execute(
                        """
                        SELECT history_id, request_frequency, prior_acceptance_rate, avg_detour_cost_score
                        FROM historical_demand
                        WHERE source_stop_id = ? AND destination_stop_id = ?
                          AND time_of_day = ? AND day_of_week = ?
                        LIMIT 1
                        """,
                        (cluster.source_stop_id, dsid, cluster.cluster_time_window, cluster.day_of_week),
                    ).fetchone()
                    if row:
                        new_freq = int(row["request_frequency"]) + 1
                        new_rate = round(0.85 * float(row["prior_acceptance_rate"]) + 0.15 * approved_flag, 3)
                        new_cost = round(0.85 * float(row["avg_detour_cost_score"]) + 0.15 * detour_cost_score, 3)
                        conn.execute(
                            """
                            UPDATE historical_demand
                            SET request_frequency = ?, prior_acceptance_rate = ?, avg_detour_cost_score = ?
                            WHERE history_id = ?
                            """,
                            (new_freq, new_rate, new_cost, row["history_id"]),
                        )
                    else:
                        dest_name = (
                            str(stops_by_id[dsid]["stop_name"])
                            if stops_by_id and dsid in stops_by_id
                            else dsid
                        )
                        cnt = conn.execute("SELECT COUNT(*) FROM historical_demand").fetchone()[0]
                        hid = f"LIVE_HIS_{cnt + 1:05d}"
                        conn.execute(
                            """
                            INSERT INTO historical_demand (
                                history_id, source_stop, source_stop_id, destination_stop, destination_stop_id,
                                time_of_day, day_of_week, avg_passenger_count, request_frequency,
                                repeated_demand_pattern, prior_acceptance_rate, avg_detour_cost_score,
                                recommended_route_id
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                hid, cluster.source_area, cluster.source_stop_id, dest_name, dsid,
                                cluster.cluster_time_window, cluster.day_of_week, float(pax), 1,
                                "Occasional", 0.75 if approved_flag else 0.25, detour_cost_score,
                                dec.final_primary_route_id if dec.final_primary_route_id != "NONE" else suggested_route_id,
                            ),
                        )

    def get_decision_count(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM operator_decisions").fetchone()[0])

    def get_request_status(self, request_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM requests WHERE request_id = ?", (request_id,)).fetchone()
            if not row:
                return None
            out = dict(row)
            notifications: List[Dict[str, Any]] = []
            if out.get("cluster_id"):
                dec = conn.execute(
                    "SELECT * FROM operator_decisions WHERE cluster_id = ? ORDER BY decision_time DESC LIMIT 1",
                    (out["cluster_id"],),
                ).fetchone()
                if dec:
                    out["operator_decision"] = dict(dec)
                notifications = [
                    dict(n)
                    for n in conn.execute(
                        """
                        SELECT notification_id, cluster_id, stage, recipient_role, message, created_at
                        FROM notifications
                        WHERE cluster_id = ? AND recipient_role = 'passenger'
                        ORDER BY notification_id ASC
                        """,
                        (out["cluster_id"],),
                    ).fetchall()
                ]
            out["notifications"] = notifications
            return out

    def get_corridor_analytics(self) -> Dict[str, Any]:
        with self._connect() as conn:
            total_req = conn.execute("SELECT COUNT(*) FROM requests").fetchone()[0]
            esp_req = conn.execute(
                "SELECT COUNT(*) FROM requests WHERE source_stop_id = 'bus_esplanade' OR destination_stop_id = 'bus_esplanade'"
            ).fetchone()[0]
            dec_counts = dict(
                conn.execute(
                    "SELECT operator_approved_or_rejected, COUNT(*) FROM operator_decisions GROUP BY operator_approved_or_rejected"
                ).fetchall()
            )
            top_corridors = [
                dict(r)
                for r in conn.execute(
                    "SELECT source_stop, destination_stop, time_of_day, request_frequency, prior_acceptance_rate "
                    "FROM historical_demand ORDER BY request_frequency DESC LIMIT 10"
                ).fetchall()
            ]
        return {
            "total_requests": total_req,
            "esplanade_requests": esp_req,
            "operator_decision_counts": dec_counts,
            "top_recurring_corridors": top_corridors,
        }
