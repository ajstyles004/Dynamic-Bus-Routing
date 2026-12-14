"""
FastAPI REST API Service for Testing & Validating the Kolkata DRT System.

Implements the full backend contract from `PROJECT_IMPLEMENTATION_PLAN.md`:
- GET  /api/v1/health
- GET  /api/v1/stops/search?q=...
- POST /api/v1/requests
- GET  /api/v1/requests/{request_id}
- POST /api/v1/pipeline/cluster-and-evaluate
- GET  /api/v1/operator/recommendations
- POST /api/v1/operator/decisions
- GET  /api/v1/analytics/corridors
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from engine.data_loader import load_transit_context, norm_key
from engine.pipeline import TransitDecisionPipeline
from engine.rolling_horizon import RollingHorizonManager
from engine.storage import TransitDatabase
from ml_pipeline.retrain_pipeline import run_adaptive_retrain


class LiveRequestPayload(BaseModel):
    request_id: Optional[str] = None
    source_stop: str = Field(..., min_length=1)
    destination_stop: str = Field(..., min_length=1)
    number_of_passengers: int
    preferred_detour_time: str
    day_of_week: str = "Tuesday"
    request_time: Optional[str] = None
    requested_time_period: Optional[str] = None
    evaluate_immediately: bool = True


class EvaluateWindowPayload(BaseModel):
    current_time_hhmm: str = "14:15"
    merge_feeders: bool = False


class OperatorDecisionPayload(BaseModel):
    cluster_id: str
    action: str = Field(..., pattern="^(Approved|Modified & Approved|Rejected)$")
    option_index: int = 0
    operator_reason: str = ""


class SlaCheckPayload(BaseModel):
    current_time_hhmm: str
    sla_minutes: int = 5


def create_app(
    base_dir: Path = BASE_DIR,
    db_path: Optional[Path] = None,
    retrain_threshold: int = 50,
) -> FastAPI:
    app = FastAPI(
        title="Kolkata Hybrid DRT Decision-Support API",
        version="1.0.0",
    )

    resolved_db = db_path or (base_dir / "data" / "transit_drt.db")
    db = TransitDatabase(resolved_db)
    db.seed_from_csvs(base_dir)

    pipeline = TransitDecisionPipeline(base_dir)
    horizon = RollingHorizonManager(pipeline, horizon_minutes=30)

    app.state.db = db
    app.state.pipeline = pipeline
    app.state.horizon = horizon
    app.state.retrain_threshold = retrain_threshold
    app.state.last_retrain_decision_count = db.get_decision_count()

    @app.get("/api/v1/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "routes_loaded": len(pipeline.ctx.static_by_route),
            "esplanade_routes": len(pipeline.ctx.esplanade_routes),
            "db_tables": db.table_counts(),
        }

    @app.get("/api/v1/stops/search")
    def search_stops(q: str = Query(..., min_length=1)) -> Dict[str, Any]:
        qn = norm_key(q)
        matches = []
        seen_ids = set()

        # Check aliases first, then canonical stop names
        for key_str, sid in pipeline.ctx.stop_name_lookup.items():
            if qn in key_str and sid not in seen_ids:
                seen_ids.add(sid)
                info = pipeline.ctx.stops_by_id[sid]
                matches.append(
                    {
                        "stop_id": sid,
                        "stop_name": info["stop_name"],
                        "matched_term": key_str,
                        "routes_count": len(pipeline.ctx.stop_to_routes.get(sid, [])),
                    }
                )
            if len(matches) >= 15:
                break
        return {"query": q, "results": matches}

    @app.post("/api/v1/requests")
    def submit_request(payload: LiveRequestPayload) -> Dict[str, Any]:
        req_id = payload.request_id or f"API_REQ_{datetime.now().strftime('%H%M%S%f')[:10]}"
        raw = payload.model_dump()
        raw["request_id"] = req_id
        current_hhmm = payload.preferred_detour_time if ":" in payload.preferred_detour_time else "14:15"

        if payload.evaluate_immediately:
            res = horizon.submit_and_reoptimize([raw], current_time_hhmm=current_hhmm)
            if res["rejected_now"]:
                rej = res["rejected_now"][0]
                db.save_request(rej)
                raise HTTPException(status_code=400, detail=rej.rejection_reason)
            acc = res["accepted_now"][0]
            db.save_request(acc)
            for bundle in res["active_bundles"]:
                db.save_cluster_bundle(bundle)
            return {
                "request": asdict(acc),
                "active_clusters_evaluated": len(res["active_bundles"]),
                "stage_1_alerts": [
                    {
                        "cluster_id": b.cluster.cluster_id,
                        **b.stage_1_notifications,
                    }
                    for b in res["active_bundles"]
                ],
            }

        val = pipeline.validator.validate(
            request_id=req_id,
            source_stop=payload.source_stop,
            destination_stop=payload.destination_stop,
            number_of_passengers=payload.number_of_passengers,
            preferred_detour_time=payload.preferred_detour_time,
            day_of_week=payload.day_of_week,
            request_time=payload.request_time,
            requested_time_period=payload.requested_time_period,
        )
        db.save_request(val)
        if val.status == "rejected":
            raise HTTPException(status_code=400, detail=val.rejection_reason)
        horizon.pending_requests[val.request_id] = val
        return {"request": asdict(val), "active_clusters_evaluated": 0}

    @app.get("/api/v1/requests/{request_id}")
    def get_request(request_id: str) -> Dict[str, Any]:
        rec = db.get_request_status(request_id)
        if not rec:
            raise HTTPException(status_code=404, detail=f"Request '{request_id}' not found")
        return rec

    @app.post("/api/v1/pipeline/cluster-and-evaluate")
    def run_rolling_horizon(payload: EvaluateWindowPayload) -> Dict[str, Any]:
        res = horizon.submit_and_reoptimize(
            [],
            current_time_hhmm=payload.current_time_hhmm,
            merge_feeders=payload.merge_feeders,
        )
        for bundle in res["active_bundles"]:
            db.save_cluster_bundle(bundle)
        return {
            "evaluated_at": payload.current_time_hhmm,
            "expired_count": res["expired_count"],
            "active_clusters": [
                {
                    "cluster_id": b.cluster.cluster_id,
                    "source_area": b.cluster.source_area,
                    "destination_breakdown": b.cluster.destination_breakdown,
                    "total_passengers": b.cluster.total_passengers,
                    "demand_score": b.cluster.demand_score,
                    "priority_label": b.cluster.priority_label,
                    "top_option": asdict(b.recommended_options[0]),
                    "stage_1_notifications": b.stage_1_notifications,
                }
                for b in res["active_bundles"]
            ],
        }

    @app.get("/api/v1/operator/recommendations")
    def list_recommendations() -> Dict[str, Any]:
        recs = []
        for cid, b in horizon.active_recommendations.items():
            recs.append(
                {
                    "cluster_id": cid,
                    "source_area": b.cluster.source_area,
                    "destination_breakdown": b.cluster.destination_breakdown,
                    "total_passengers": b.cluster.total_passengers,
                    "requested_time_period": b.cluster.requested_time_period,
                    "preferred_detour_time": b.cluster.preferred_detour_time,
                    "demand_score": b.cluster.demand_score,
                    "priority_label": b.cluster.priority_label,
                    "active_option_index": b.active_option_index,
                    "sla_escalations": b.sla_escalations,
                    "contacted_at_hhmm": b.contacted_at_hhmm,
                    "options": [asdict(o) for o in b.recommended_options[:5]],
                    "stage_1_notifications": b.stage_1_notifications,
                }
            )
        return {"pending_count": len(recs), "recommendations": recs}

    @app.post("/api/v1/operator/decisions")
    def submit_operator_decision(payload: OperatorDecisionPayload) -> Dict[str, Any]:
        bundle = horizon.active_recommendations.get(payload.cluster_id)
        if not bundle:
            raise HTTPException(
                status_code=404,
                detail=f"Cluster '{payload.cluster_id}' not found in active recommendations",
            )
        if not (0 <= payload.option_index < len(bundle.recommended_options)):
            raise HTTPException(status_code=400, detail="option_index out of range")

        chosen_opt = bundle.recommended_options[payload.option_index]
        cluster_snapshot = bundle.cluster
        dec = horizon.finalize_cluster_decision(
            cluster_id=payload.cluster_id,
            action=payload.action,
            option_index=payload.option_index,
            operator_reason=payload.operator_reason,
        )
        db.save_operator_decision(
            dec,
            feasibility_id=chosen_opt.primary_feasibility_id,
            suggested_route_id=chosen_opt.primary_route_id,
            cluster=cluster_snapshot,
            detour_cost_score=chosen_opt.combined_detour_cost,
            stops_by_id=pipeline.ctx.stops_by_id,
        )

        # Trigger adaptive retraining automatically once threshold of new DB decisions is reached
        total_decs = db.get_decision_count()
        new_since = total_decs - app.state.last_retrain_decision_count
        retrain_status: Dict[str, Any] = {
            "retrained": False,
            "new_decisions_since_retrain": new_since,
            "threshold": app.state.retrain_threshold,
        }
        if new_since >= app.state.retrain_threshold:
            retrain_res = run_adaptive_retrain(
                new_decisions_count=new_since,
                min_decisions_threshold=app.state.retrain_threshold,
                db_path=db.db_path,
            )
            retrain_status = retrain_res
            if retrain_res.get("retrained") and retrain_res["entry"]["promoted"]:
                app.state.last_retrain_decision_count = total_decs
                pipeline.ctx = load_transit_context(base_dir)

        return {"decision": asdict(dec), "adaptive_retrain": retrain_status}

    @app.post("/api/v1/operator/check-sla")
    def check_operator_sla(payload: SlaCheckPayload) -> Dict[str, Any]:
        escalations = horizon.check_operator_sla_timeouts(
            current_time_hhmm=payload.current_time_hhmm,
            sla_minutes=payload.sla_minutes,
        )
        for esc in escalations:
            bundle = horizon.active_recommendations.get(esc["cluster_id"])
            if bundle:
                db.save_cluster_bundle(bundle)
        return {
            "checked_at": payload.current_time_hhmm,
            "sla_minutes": payload.sla_minutes,
            "escalated_count": len(escalations),
            "escalations": escalations,
        }

    @app.get("/api/v1/analytics/corridors")
    def corridor_analytics() -> Dict[str, Any]:
        return db.get_corridor_analytics()

    return app


app = create_app()
