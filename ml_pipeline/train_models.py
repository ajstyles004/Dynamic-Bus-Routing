"""
Unified 5-Fold Cross-Validation Training & Benchmarking Suite.

Pipeline:
1. Calls `load_and_preprocess_all()` to ingest, clean, normalize, and join ALL
   4 backbone CSVs + ALL 10 created datasets (`datasets/*.csv`).
2. Calls `run_feature_selection()` (VarianceThreshold + collinearity |r| > 0.96
   pruning + Mutual Information & Tree Importance ranking).
3. Trains and 5-fold cross-validates all 6 models strictly on the selected features:
   - Demand Score Regressor -> `demand_scorer.joblib`
   - Demand Priority Classifier -> `demand_priority_clf.joblib`
   - Feasibility Classifier -> `feasibility_clf.joblib`
   - Detour Cost Regressor -> `detour_cost_reg.joblib`
   - Impact Severity Classifier -> `impact_clf.joblib`
   - Operator-Acceptance Candidate Ranker -> `route_ranker.joblib`

Saves artifacts, `selected_features.json`, and `metrics_report.json` in `artifacts/v1/`.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier, XGBRegressor

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from ml_pipeline.data_preprocessing import load_and_preprocess_all
from ml_pipeline.feature_selection import run_feature_selection

ARTIFACT_DIR = BASE_DIR / "artifacts" / "v1"


def make_preprocessor(df: pd.DataFrame) -> ColumnTransformer:
    cat_cols = [c for c in df.columns if df[c].dtype == "object"]
    num_cols = [c for c in df.columns if c not in cat_cols]
    transformers = []
    if num_cols:
        transformers.append(("num", StandardScaler(), num_cols))
    if cat_cols:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
        )
    return ColumnTransformer(transformers=transformers)


def _safe_cv(y: np.ndarray, n_splits: int = 5):
    _, counts = np.unique(y, return_counts=True)
    if counts.min() >= n_splits:
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    return KFold(n_splits=n_splits, shuffle=True, random_state=42)


def train_and_evaluate(db_path: Path | None = None) -> dict:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    prep = load_and_preprocess_all(BASE_DIR, db_path=db_path)
    fs_report = run_feature_selection(prep)

    selected_features = {
        task: info["selected_features"] for task, info in fs_report.items()
    }
    (ARTIFACT_DIR / "selected_features.json").write_text(
        json.dumps(selected_features, indent=2), encoding="utf-8"
    )

    report: dict = {"selected_features": selected_features}
    kf5 = KFold(n_splits=5, shuffle=True, random_state=42)

    # ------------------------------------------------------------------
    # 1. Demand Scoring Regressor (demand_score)
    # ------------------------------------------------------------------
    dem_cols = selected_features["demand_scoring"]
    X_dem = prep.demand_df[dem_cols]
    y_dem_score = prep.demand_df["demand_score"].values

    dem_reg_candidates = {
        "Ridge": Ridge(alpha=1.0),
        "RandomForestRegressor": RandomForestRegressor(n_estimators=160, random_state=42),
        "XGBRegressor": XGBRegressor(
            n_estimators=160, max_depth=4, learning_rate=0.06, random_state=42, verbosity=0
        ),
    }
    dem_reg_results = {}
    best_dem_reg_name, best_dem_reg_pipe, best_rmse = None, None, float("inf")
    for name, est in dem_reg_candidates.items():
        pipe = Pipeline([("prep", make_preprocessor(X_dem)), ("est", est)])
        preds = cross_val_predict(pipe, X_dem, y_dem_score, cv=kf5)
        mae = float(mean_absolute_error(y_dem_score, preds))
        rmse = float(np.sqrt(mean_squared_error(y_dem_score, preds)))
        dem_reg_results[name] = {"mae": round(mae, 4), "rmse": round(rmse, 4)}
        if rmse < best_rmse:
            best_rmse = rmse
            best_dem_reg_name = name
            best_dem_reg_pipe = pipe

    best_dem_reg_pipe.fit(X_dem, y_dem_score)
    joblib.dump(best_dem_reg_pipe, ARTIFACT_DIR / "demand_scorer.joblib")
    report["demand_score_regression"] = {
        "selected_model": best_dem_reg_name,
        "feature_count": len(dem_cols),
        "candidates": dem_reg_results,
    }

    # ------------------------------------------------------------------
    # 2. Demand Priority Classifier (Low / Medium / High)
    # ------------------------------------------------------------------
    le_prio = LabelEncoder()
    y_dem_prio = le_prio.fit_transform(prep.demand_df["priority_label"])
    skf_dem = _safe_cv(y_dem_prio)

    dem_clf_candidates = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "RandomForestClassifier": RandomForestClassifier(n_estimators=160, random_state=42),
        "XGBClassifier": XGBClassifier(
            n_estimators=160, max_depth=4, learning_rate=0.06, random_state=42, eval_metric="mlogloss", verbosity=0
        ),
    }
    dem_clf_results = {}
    best_dem_clf_name, best_dem_clf_pipe, best_f1 = None, None, -1.0
    for name, est in dem_clf_candidates.items():
        pipe = Pipeline([("prep", make_preprocessor(X_dem)), ("est", est)])
        probs = cross_val_predict(pipe, X_dem, y_dem_prio, cv=skf_dem, method="predict_proba")
        preds = np.argmax(probs, axis=1)
        acc = float(accuracy_score(y_dem_prio, preds))
        f1 = float(f1_score(y_dem_prio, preds, average="macro"))
        auc = float(roc_auc_score(y_dem_prio, probs, multi_class="ovr"))
        dem_clf_results[name] = {"accuracy": round(acc, 4), "macro_f1": round(f1, 4), "roc_auc_ovr": round(auc, 4)}
        if f1 > best_f1:
            best_f1 = f1
            best_dem_clf_name = name
            best_dem_clf_pipe = pipe

    best_dem_clf_pipe.fit(X_dem, y_dem_prio)
    joblib.dump(
        {"model": best_dem_clf_pipe, "label_encoder": le_prio},
        ARTIFACT_DIR / "demand_priority_clf.joblib",
    )
    report["demand_priority_classification"] = {
        "selected_model": best_dem_clf_name,
        "feature_count": len(dem_cols),
        "candidates": dem_clf_results,
    }

    # ------------------------------------------------------------------
    # 3. Feasibility Prediction Classifier
    # ------------------------------------------------------------------
    fea_cols = selected_features["feasibility_prediction"]
    X_fea = prep.feasibility_df[fea_cols]
    y_fea = (prep.feasibility_df["feasible_or_not"] == "Feasible").astype(int).values
    skf_fea = _safe_cv(y_fea)

    fea_candidates = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "RandomForestClassifier": RandomForestClassifier(n_estimators=180, random_state=42),
        "LGBMClassifier": LGBMClassifier(
            n_estimators=160, max_depth=4, learning_rate=0.05, random_state=42, verbose=-1
        ),
    }
    fea_results = {}
    best_fea_name, best_fea_pipe, best_fea_f1 = None, None, -1.0
    for name, est in fea_candidates.items():
        pipe = Pipeline([("prep", make_preprocessor(X_fea)), ("est", est)])
        probs = cross_val_predict(pipe, X_fea, y_fea, cv=skf_fea, method="predict_proba")[:, 1]
        preds = (probs >= 0.5).astype(int)
        acc = float(accuracy_score(y_fea, preds))
        prec = float(precision_score(y_fea, preds))
        rec = float(recall_score(y_fea, preds))
        f1 = float(f1_score(y_fea, preds))
        auc = float(roc_auc_score(y_fea, probs))
        cm = confusion_matrix(y_fea, preds).tolist()
        fea_results[name] = {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "roc_auc": round(auc, 4),
            "confusion_matrix": cm,
        }
        if f1 > best_fea_f1:
            best_fea_f1 = f1
            best_fea_name = name
            best_fea_pipe = pipe

    best_fea_pipe.fit(X_fea, y_fea)
    joblib.dump(best_fea_pipe, ARTIFACT_DIR / "feasibility_clf.joblib")
    report["feasibility_classification"] = {
        "selected_model": best_fea_name,
        "feature_count": len(fea_cols),
        "candidates": fea_results,
    }

    # ------------------------------------------------------------------
    # 4. Detour Cost Regressor & Impact Classifier
    # ------------------------------------------------------------------
    det_cols = selected_features["detour_and_impact"]
    X_det = prep.detour_df[det_cols]
    y_det_cost = prep.detour_df["detour_cost_score"].values

    det_reg_candidates = {
        "Ridge": Ridge(alpha=1.0),
        "RandomForestRegressor": RandomForestRegressor(n_estimators=160, random_state=42),
        "XGBRegressor": XGBRegressor(
            n_estimators=160, max_depth=4, learning_rate=0.06, random_state=42, verbosity=0
        ),
    }
    det_reg_results = {}
    best_det_name, best_det_pipe, best_det_mae = None, None, float("inf")
    for name, est in det_reg_candidates.items():
        pipe = Pipeline([("prep", make_preprocessor(X_det)), ("est", est)])
        preds = cross_val_predict(pipe, X_det, y_det_cost, cv=kf5)
        mae = float(mean_absolute_error(y_det_cost, preds))
        rmse = float(np.sqrt(mean_squared_error(y_det_cost, preds)))
        mape = float(np.mean(np.abs((y_det_cost - preds) / np.clip(y_det_cost, 0.1, None))) * 100.0)
        det_reg_results[name] = {"mae": round(mae, 4), "rmse": round(rmse, 4), "mape_pct": round(mape, 2)}
        if mae < best_det_mae:
            best_det_mae = mae
            best_det_name = name
            best_det_pipe = pipe

    best_det_pipe.fit(X_det, y_det_cost)
    joblib.dump(best_det_pipe, ARTIFACT_DIR / "detour_cost_reg.joblib")
    report["detour_cost_regression"] = {
        "selected_model": best_det_name,
        "feature_count": len(det_cols),
        "candidates": det_reg_results,
    }

    le_imp = LabelEncoder()
    y_imp = le_imp.fit_transform(prep.detour_df["impact_level"])
    cv_imp = _safe_cv(y_imp)
    imp_pipe = Pipeline(
        [("prep", make_preprocessor(X_det)), ("est", RandomForestClassifier(n_estimators=160, random_state=42))]
    )
    imp_preds = cross_val_predict(imp_pipe, X_det, y_imp, cv=cv_imp)
    imp_pipe.fit(X_det, y_imp)
    joblib.dump({"model": imp_pipe, "label_encoder": le_imp}, ARTIFACT_DIR / "impact_clf.joblib")
    report["impact_classification"] = {
        "selected_model": "RandomForestClassifier",
        "feature_count": len(det_cols),
        "accuracy": round(float(accuracy_score(y_imp, imp_preds)), 4),
        "weighted_f1": round(float(f1_score(y_imp, imp_preds, average="weighted")), 4),
    }

    # ------------------------------------------------------------------
    # 5. Operator-Acceptance Candidate Ranker
    # ------------------------------------------------------------------
    rnk_cols = selected_features["operator_acceptance_ranker"]
    X_rnk = prep.ranker_df[rnk_cols]
    y_rnk = prep.ranker_df["operator_approved_or_rejected"].str.contains("Approved", na=False).astype(int).values
    skf_rnk = _safe_cv(y_rnk)

    rnk_candidates = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "RandomForestClassifier": RandomForestClassifier(n_estimators=160, random_state=42),
        "LGBMClassifier": LGBMClassifier(
            n_estimators=120, max_depth=3, learning_rate=0.05, random_state=42, verbose=-1
        ),
    }
    rnk_results = {}
    best_rnk_name, best_rnk_pipe, best_rnk_auc = None, None, -1.0
    for name, est in rnk_candidates.items():
        pipe = Pipeline([("prep", make_preprocessor(X_rnk)), ("est", est)])
        probs = cross_val_predict(pipe, X_rnk, y_rnk, cv=skf_rnk, method="predict_proba")[:, 1]
        preds = (probs >= 0.5).astype(int)
        acc = float(accuracy_score(y_rnk, preds))
        f1 = float(f1_score(y_rnk, preds))
        auc = float(roc_auc_score(y_rnk, probs))
        rnk_results[name] = {"accuracy": round(acc, 4), "f1": round(f1, 4), "roc_auc": round(auc, 4)}
        if auc > best_rnk_auc:
            best_rnk_auc = auc
            best_rnk_name = name
            best_rnk_pipe = pipe

    best_rnk_pipe.fit(X_rnk, y_rnk)
    joblib.dump(best_rnk_pipe, ARTIFACT_DIR / "route_ranker.joblib")
    report["operator_acceptance_ranker"] = {
        "selected_model": best_rnk_name,
        "feature_count": len(rnk_cols),
        "candidates": rnk_results,
    }

    report_path = ARTIFACT_DIR / "metrics_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nSaved all 6 trained artifacts on selected features -> {ARTIFACT_DIR}")
    return report


if __name__ == "__main__":
    train_and_evaluate()
