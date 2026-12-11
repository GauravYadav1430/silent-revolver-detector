"""Clean analytics & scikit-learn inference service for Project 2."""

import json
import os
from typing import Any, Dict, List

import joblib
import pandas as pd

from backend.schemas import DefaultPredictRequest, DefaultPredictResponse, FeatureImpact

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACT_DIR = os.path.join(BASE_DIR, "artifacts")
DATA_PATH = os.path.join(ARTIFACT_DIR, "default_app_data.json")
BUNDLE_PATH = os.path.join(ARTIFACT_DIR, "default_models.joblib")

VALID_STRATEGIES = {"gradient_boosting", "expected_loss", "logistic_regression"}


class DefaultEarlyWarningService:
    def __init__(self, data_path: str = DATA_PATH, bundle_path: str = BUNDLE_PATH):
        if not os.path.exists(data_path) or not os.path.exists(bundle_path):
            raise FileNotFoundError(
                f"Artifacts missing in '{ARTIFACT_DIR}'. Run `python ml/train_default_pipeline.py` first."
            )
        with open(data_path, "r", encoding="utf-8") as f:
            self.data: Dict[str, Any] = json.load(f)

        bundle = joblib.load(bundle_path)
        self.features: List[str] = bundle["features"]
        self.pipelines: Dict[str, Any] = bundle["pipelines"]
        self.explainability: Dict[str, Any] = bundle["explainability"]

        self._clients_by_id: Dict[int, Dict[str, Any]] = {
            c["id"]: c for c in self.data["clients"]
        }

    def get_overview(self) -> Dict[str, Any]:
        return {
            "project": self.data["project"],
            "split_summary": self.data["split_summary"],
            "flaw_proof": self.data["flaw_proof"],
            "delay_chart": self.data["delay_chart"],
            "strategy_comparison": self.data["strategy_comparison"],
            "explainability": self.data["explainability"],
        }

    def get_alerts(self, strategy: str = "gradient_boosting", budget: int = 100, limit_rows: int = 50) -> Dict[str, Any]:
        if strategy not in VALID_STRATEGIES:
            raise ValueError(f"Invalid strategy '{strategy}'. Choose from {sorted(VALID_STRATEGIES)}")
        if budget not in {100, 250, 500}:
            raise ValueError("Budget must be 100, 250, or 500.")

        ml_ranked = sorted(self.data["clients"], key=lambda c: c["ranks"][strategy])[:budget]
        base_ranked = sorted(self.data["clients"], key=lambda c: c["ranks"]["baseline"])[:budget]

        strat_stats = next(s for s in self.data["strategy_comparison"] if s["key"] == strategy)["budgets"][str(budget)]
        base_stats = next(s for s in self.data["strategy_comparison"] if s["key"] == "baseline")["budgets"][str(budget)]

        return {
            "strategy": strategy,
            "budget": budget,
            "ml_summary": strat_stats,
            "baseline_summary": base_stats,
            "ml_top_rows": ml_ranked[:limit_rows],
            "baseline_top_rows": base_ranked[:limit_rows],
        }

    def get_client(self, client_id: int) -> Dict[str, Any]:
        if client_id not in self._clients_by_id:
            raise ValueError(f"Client ID {client_id} is not in the Top-500 prioritized holdout index.")
        return self._clients_by_id[client_id]

    def predict_live(self, req: DefaultPredictRequest) -> DefaultPredictResponse:
        raw_util = req.bill_amt1 / req.limit_bal
        clipped_util = max(-0.5, min(2.0, raw_util))
        util_trend = max(-2.0, min(2.0, (req.bill_amt1 - req.bill_amt6) / req.limit_bal))
        exposure = max(req.bill_amt1, 0.0)

        vals = {
            "current_utilization": clipped_util,
            "latest_delay": float(req.latest_delay),
            "delayed_months_6m": float(req.delayed_months_6m),
            "max_delay_6m": float(req.max_delay_6m),
            "avg_monthly_payment": float(req.avg_monthly_payment),
            "utilization_trend": util_trend,
            "LIMIT_BAL": float(req.limit_bal),
        }
        X = pd.DataFrame([[vals[f] for f in self.features]], columns=self.features)

        p_gb = round(float(self.pipelines["gradient_boosting"].predict_proba(X)[0, 1]), 4)
        p_lr = round(float(self.pipelines["logistic_regression"].predict_proba(X)[0, 1]), 4)
        expected_loss = round(p_gb * exposure, 2)

        impacts = []
        for fmeta in self.explainability["features"]:
            fname = fmeta["feature"]
            z = (vals[fname] - fmeta["train_mean"]) / fmeta["train_std"]
            impact = z * fmeta["lr_coef"]
            impacts.append(
                FeatureImpact(
                    feature=fname,
                    label=fmeta["label"],
                    raw_value=round(vals[fname], 4),
                    log_odds_impact=round(impact, 4),
                )
            )
        impacts.sort(key=lambda x: abs(x.log_odds_impact), reverse=True)

        if raw_util < 0.40 and req.delayed_months_6m >= 2:
            persona = "Silent Revolver (Low Util, Repeated Delays)"
        elif raw_util >= 0.80 and req.delayed_months_6m == 0:
            persona = "High-Utilization Safe Transactor"
        elif req.delayed_months_6m >= 1:
            persona = "High-Utilization Late Payer"
        else:
            persona = "Standard On-Time User"

        if p_gb >= 0.65:
            tier, action = "CRITICAL", "Priority analyst call: offer structured EMI / payment plan before cycle close."
        elif p_gb >= 0.40:
            tier, action = "HIGH", "Place in monthly early-warning queue; send automated payment reminder."
        elif p_gb >= 0.20:
            tier, action = "MODERATE", "Monitor next billing cycle; no manual call needed yet."
        else:
            tier, action = "LOW", "Safe account — save analyst call budget for higher-risk accounts."

        return DefaultPredictResponse(
            utilization_pct=round(raw_util * 100, 1),
            prob_gradient_boosting=p_gb,
            prob_logistic_regression=p_lr,
            expected_loss=expected_loss,
            risk_tier=tier,
            persona_tag=persona,
            recommended_action=action,
            feature_impacts=impacts,
        )