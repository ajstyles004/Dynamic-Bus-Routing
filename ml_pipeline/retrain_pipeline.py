"""
Adaptive Retraining & Versioned Artifact Promotion Pipeline.

Checks whether new operator decisions or updated datasets warrant retraining,
executes `train_and_evaluate()` (preprocessing -> feature selection -> 5-fold CV),
validates all acceptance gates, and logs versioned promotion results to
`artifacts/retrain_history.json`.
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from ml_pipeline.train_models import ARTIFACT_DIR, train_and_evaluate

ARTIFACTS_ROOT = BASE_DIR / "artifacts"
HISTORY_PATH = ARTIFACTS_ROOT / "retrain_history.json"


def check_gates(metrics: Dict[str, Any]) -> Dict[str, bool]:
    dem_reg = metrics["demand_score_regression"]
    dem_clf = metrics["demand_priority_classification"]
    fea_clf = metrics["feasibility_classification"]
    det_reg = metrics["detour_cost_regression"]
    imp_clf = metrics["impact_classification"]
    rnk_clf = metrics["operator_acceptance_ranker"]

    gates = {
        "demand_rmse_ok": dem_reg["candidates"][dem_reg["selected_model"]]["rmse"] <= 0.06,
        "demand_roc_auc_ok": dem_clf["candidates"][dem_clf["selected_model"]]["roc_auc_ovr"] >= 0.88,
        "feasibility_f1_ok": fea_clf["candidates"][fea_clf["selected_model"]]["f1"] >= 0.92,
        "detour_mae_ok": det_reg["candidates"][det_reg["selected_model"]]["mae"] <= 0.25,
        "impact_f1_ok": imp_clf["weighted_f1"] >= 0.90,
        "ranker_auc_ok": rnk_clf["candidates"][rnk_clf["selected_model"]]["roc_auc"] >= 0.82,
    }
    gates["all_passed"] = all(gates.values())
    return gates


def run_adaptive_retrain(
    new_decisions_count: int = 0,
    min_decisions_threshold: int = 50,
    force: bool = False,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Trigger adaptive retraining if `new_decisions_count >= min_decisions_threshold`
    or `force=True`. Reads live SQLite tables when `db_path` is provided,
    saves a versioned snapshot, and appends to `retrain_history.json`.
    """
    if not force and new_decisions_count < min_decisions_threshold:
        return {
            "retrained": False,
            "reason": f"Threshold not reached ({new_decisions_count} < {min_decisions_threshold} new decisions)",
        }

    metrics = train_and_evaluate(db_path=db_path)
    gates = check_gates(metrics)

    history = []
    if HISTORY_PATH.exists():
        history = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))

    version_tag = f"v1_rev{len(history) + 1}"
    snapshot_dir = ARTIFACTS_ROOT / version_tag
    if gates["all_passed"]:
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        for fname in ARTIFACT_DIR.glob("*"):
            if fname.is_file():
                shutil.copy2(fname, snapshot_dir / fname.name)

    entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "version_tag": version_tag,
        "triggered_by_new_decisions": new_decisions_count,
        "promoted": gates["all_passed"],
        "gates": gates,
        "selected_models": {
            "demand_score": metrics["demand_score_regression"]["selected_model"],
            "demand_priority": metrics["demand_priority_classification"]["selected_model"],
            "feasibility": metrics["feasibility_classification"]["selected_model"],
            "detour_cost": metrics["detour_cost_regression"]["selected_model"],
            "impact": metrics["impact_classification"]["selected_model"],
            "operator_ranker": metrics["operator_acceptance_ranker"]["selected_model"],
        },
    }
    history.append(entry)
    HISTORY_PATH.write_text(json.dumps(history, indent=2), encoding="utf-8")

    return {"retrained": True, "entry": entry}


if __name__ == "__main__":
    res = run_adaptive_retrain(new_decisions_count=50, force=True)
    print(json.dumps(res, indent=2))
