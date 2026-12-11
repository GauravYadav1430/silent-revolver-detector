"""
Project 2: Credit Default Early Warning — Catching Silent Revolvers Under a Fixed Call Budget
Dataset: UCI / Kaggle Default of Credit Card Clients (30,000 accounts)
Author: Gaurav Yadav (B.Tech CSE, NIT Jalandhar | AIRKRIT INDIA Pvt. Ltd.)
"""

import json
import os
import sys
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CSV = os.path.join(BASE_DIR, "UCI_Credit_Card.csv")
ARTIFACT_DIR = os.path.join(BASE_DIR, "artifacts")

TARGET = "default.payment.next.month"
PAY_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS = ["BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6"]
AMT_COLS = ["PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"]

FEATURES = [
    "current_utilization",
    "latest_delay",
    "delayed_months_6m",
    "max_delay_6m",
    "avg_monthly_payment",
    "utilization_trend",
    "LIMIT_BAL",
]

FEATURE_LABELS = {
    "current_utilization": "Current Utilization (Bill / Limit)",
    "latest_delay": "Most Recent Payment Delay (PAY_0)",
    "delayed_months_6m": "Delayed Months in Last 6 Months",
    "max_delay_6m": "Worst Delay Streak (Months)",
    "avg_monthly_payment": "6-Month Avg Payment Amount",
    "utilization_trend": "6-Month Utilization Trend",
    "LIMIT_BAL": "Assigned Credit Limit",
}

EDU_MAP = {1: "Graduate School", 2: "University", 3: "High School", 4: "Other"}
MAR_MAP = {1: "Married", 2: "Single", 3: "Other"}
SEX_MAP = {1: "Male", 2: "Female"}


def load_and_engineer(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    df["edu_label"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4}).map(EDU_MAP).fillna("Other")
    df["marriage_label"] = df["MARRIAGE"].replace({0: 3}).map(MAR_MAP).fillna("Other")
    df["sex_label"] = df["SEX"].map(SEX_MAP).fillna("Other")

    df["raw_utilization"] = df["BILL_AMT1"] / df["LIMIT_BAL"]
    df["current_utilization"] = df["raw_utilization"].clip(-0.5, 2.0)
    df["latest_delay"] = df["PAY_0"]
    df["delayed_months_6m"] = (df[PAY_COLS] >= 1).sum(axis=1)
    df["max_delay_6m"] = df[PAY_COLS].max(axis=1).clip(lower=0)
    df["total_pay_6m"] = df[AMT_COLS].clip(lower=0).sum(axis=1)
    df["avg_monthly_payment"] = df["total_pay_6m"] / 6.0
    df["utilization_trend"] = ((df["BILL_AMT1"] - df["BILL_AMT6"]) / df["LIMIT_BAL"]).clip(-2.0, 2.0)
    df["exposure_at_risk"] = df["BILL_AMT1"].clip(lower=0)

    conditions = [
        (df["raw_utilization"] < 0.40) & (df["delayed_months_6m"] >= 2),
        (df["raw_utilization"] >= 0.80) & (df["delayed_months_6m"] == 0),
        (df["delayed_months_6m"] >= 1),
    ]
    choices = [
        "Silent Revolver (<40% Util, 2+ Delays)",
        "High-Util Safe Payer (>=80% Util, 0 Delays)",
        "High-Util Late Payer",
    ]
    df["behavior_group"] = np.select(conditions, choices, default="Standard On-Time User")
    return df


def build_and_export(csv_path: str):
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    print(f"[1/4] Loading & engineering features from: {csv_path}")
    df = load_and_engineer(csv_path)

    high_safe = df[(df["raw_utilization"] >= 0.80) & (df["delayed_months_6m"] == 0)]
    silent_rev = df[(df["raw_utilization"] < 0.40) & (df["delayed_months_6m"] >= 2)]
    flaw_proof = {
        "portfolio_total_clients": int(len(df)),
        "portfolio_default_count": int(df[TARGET].sum()),
        "portfolio_default_rate": round(float(df[TARGET].mean()), 4),
        "high_util_safe_count": int(len(high_safe)),
        "high_util_safe_default_rate": round(float(high_safe[TARGET].mean()), 4),
        "silent_revolver_count": int(len(silent_rev)),
        "silent_revolver_default_rate": round(float(silent_rev[TARGET].mean()), 4),
        "risk_multiplier": round(float(silent_rev[TARGET].mean() / high_safe[TARGET].mean()), 2),
    }

    delay_labels = {
        -2: "No Spend (-2)",
        -1: "Paid Full (-1)",
        0: "Revolving (0)",
        1: "1 Mo Late",
        2: "2 Mo Late",
        3: "3+ Mo Late",
    }
    df["_pay0_bucket"] = df["PAY_0"].clip(upper=3)
    delay_chart = []
    for bucket in [-2, -1, 0, 1, 2, 3]:
        sub = df[df["_pay0_bucket"] == bucket]
        delay_chart.append({
            "bucket": delay_labels[bucket],
            "clients": int(len(sub)),
            "defaulters": int(sub[TARGET].sum()),
            "default_rate": round(float(sub[TARGET].mean()), 4),
        })

    print("[2/4] Splitting 80/20 stratified & training Logistic Regression + Gradient Boosting...")
    train_df, test_df = train_test_split(df, test_size=0.20, stratify=df[TARGET], random_state=42)
    test_df = test_df.copy()

    pipelines = {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, random_state=42)),
        ]),
        "gradient_boosting": Pipeline([
            ("clf", GradientBoostingClassifier(n_estimators=120, max_depth=3, learning_rate=0.06, random_state=42)),
        ]),
    }

    for key, pipe in pipelines.items():
        pipe.fit(train_df[FEATURES], train_df[TARGET])
        test_df[f"score_{key}"] = pipe.predict_proba(test_df[FEATURES])[:, 1]

    test_df["score_baseline"] = test_df["raw_utilization"]
    test_df["expected_loss"] = test_df["score_gradient_boosting"] * test_df["exposure_at_risk"]

    strategies = {
        "gradient_boosting": ("Gradient Boosting (ML Probability)", "score_gradient_boosting"),
        "expected_loss": ("Expected Loss Priority (Prob x Bill)", "expected_loss"),
        "logistic_regression": ("Logistic Regression (Explainable)", "score_logistic_regression"),
        "baseline": ("Naive Utilization Rule (Bill / Limit)", "score_baseline"),
    }

    for skey, (_, scol) in strategies.items():
        test_df = test_df.sort_values([scol, "ID"], ascending=[False, True]).reset_index(drop=True)
        test_df[f"rank_{skey}"] = np.arange(1, len(test_df) + 1)

    print("[3/4] Evaluating budgets (100, 250, 500) on 6,000 holdout accounts...")
    base_rate = float(test_df[TARGET].mean())
    strategy_comparison = []
    for skey, (sname, scol) in strategies.items():
        auc = float(roc_auc_score(test_df[TARGET], test_df[scol]))
        ap = float(average_precision_score(test_df[TARGET], test_df[scol]))
        budgets_out = {}
        for B in [100, 250, 500]:
            top = test_df[test_df[f"rank_{skey}"] <= B]
            caught = int(top[TARGET].sum())
            non_def = B - caught
            silent_caught = int(((top[TARGET] == 1) & (top["raw_utilization"] < 0.40)).sum())
            exposure_saved = float(top.loc[top[TARGET] == 1, "exposure_at_risk"].sum())
            prec = caught / B
            budgets_out[str(B)] = {
                "alerts_issued": B,
                "defaulters_caught": caught,
                "false_alarms": non_def,
                "precision": round(prec, 4),
                "lift": round(prec / base_rate, 2),
                "silent_revolvers_caught": silent_caught,
                "exposure_protected": round(exposure_saved, 2),
            }
        strategy_comparison.append({
            "key": skey,
            "name": sname,
            "roc_auc": round(auc, 4),
            "pr_auc": round(ap, 4),
            "budgets": budgets_out,
        })

    lr_scaler = pipelines["logistic_regression"].named_steps["scaler"]
    lr_clf = pipelines["logistic_regression"].named_steps["clf"]
    gb_imp = pipelines["gradient_boosting"].named_steps["clf"].feature_importances_
    explainability = {
        "lr_intercept": round(float(lr_clf.intercept_[0]), 4),
        "features": [
            {
                "feature": f,
                "label": FEATURE_LABELS[f],
                "train_mean": round(float(lr_scaler.mean_[i]), 4),
                "train_std": round(float(lr_scaler.scale_[i]), 4),
                "lr_coef": round(float(lr_clf.coef_[0][i]), 4),
                "gb_importance": round(float(gb_imp[i]), 4),
            }
            for i, f in enumerate(FEATURES)
        ],
    }

    keep_mask = (
        (test_df["rank_gradient_boosting"] <= 500)
        | (test_df["rank_expected_loss"] <= 500)
        | (test_df["rank_logistic_regression"] <= 500)
        | (test_df["rank_baseline"] <= 500)
    )
    export_df = test_df[keep_mask].copy()

    silent_candidates = export_df[
        (export_df[TARGET] == 1)
        & (export_df["raw_utilization"] < 0.35)
        & (export_df["raw_utilization"] > 0.05)
        & (export_df["rank_gradient_boosting"] <= 50)
        & (export_df["rank_baseline"] > 2000)
    ].sort_values("rank_gradient_boosting")
    featured_client_id = int(silent_candidates.iloc[0]["ID"]) if len(silent_candidates) else int(export_df.iloc[0]["ID"])

    clients_records = []
    for _, r in export_df.iterrows():
        clients_records.append({
            "id": int(r["ID"]),
            "limit_bal": round(float(r["LIMIT_BAL"]), 2),
            "age": int(r["AGE"]),
            "sex": r["sex_label"],
            "education": r["edu_label"],
            "marriage": r["marriage_label"],
            "behavior_group": r["behavior_group"],
            "bill_amt1": round(float(r["BILL_AMT1"]), 2),
            "pay_amt1": round(float(r["PAY_AMT1"]), 2),
            "exposure_at_risk": round(float(r["exposure_at_risk"]), 2),
            "raw_utilization": round(float(r["raw_utilization"]), 4),
            "latest_delay": int(r["latest_delay"]),
            "delayed_months_6m": int(r["delayed_months_6m"]),
            "max_delay_6m": int(r["max_delay_6m"]),
            "avg_monthly_payment": round(float(r["avg_monthly_payment"]), 2),
            "utilization_trend": round(float(r["utilization_trend"]), 4),
            "actual_default": int(r[TARGET]),
            "scores": {
                "gradient_boosting": round(float(r["score_gradient_boosting"]), 4),
                "logistic_regression": round(float(r["score_logistic_regression"]), 4),
                "expected_loss": round(float(r["expected_loss"]), 2),
                "baseline": round(float(r["score_baseline"]), 4),
            },
            "ranks": {
                "gradient_boosting": int(r["rank_gradient_boosting"]),
                "expected_loss": int(r["rank_expected_loss"]),
                "logistic_regression": int(r["rank_logistic_regression"]),
                "baseline": int(r["rank_baseline"]),
            },
            "timeline_6m": [
                {
                    "month": lbl,
                    "bill": round(float(r[bcol]), 2),
                    "payment": round(float(r[acol]), 2),
                    "delay_status": int(r[pcol]),
                }
                for lbl, bcol, acol, pcol in zip(
                    ["Apr (M-5)", "May (M-4)", "Jun (M-3)", "Jul (M-2)", "Aug (M-1)", "Sep (Current)"],
                    reversed(BILL_COLS),
                    reversed(AMT_COLS),
                    reversed(PAY_COLS),
                )
            ],
        })

    bundle_path = os.path.join(ARTIFACT_DIR, "default_models.joblib")
    joblib.dump({"features": FEATURES, "pipelines": pipelines, "explainability": explainability}, bundle_path)

    app_data = {
        "project": {
            "title": "Silent Revolver Detector — Credit Default Early Warning",
            "subtitle": "Catching Next-Month Payment Defaults Under Fixed Analyst Call Budgets (30,000 Real Accounts)",
            "author": "Gaurav Yadav",
            "affiliation": "B.Tech CSE, NIT Jalandhar | Data Analyst Intern, AIRKRIT INDIA Pvt. Ltd.",
        },
        "split_summary": {
            "total_accounts": int(len(df)),
            "train_accounts": int(len(train_df)),
            "test_accounts": int(len(test_df)),
            "test_defaulters": int(test_df[TARGET].sum()),
            "test_default_rate": round(base_rate, 4),
            "indexed_top_clients": len(clients_records),
            "featured_silent_revolver_id": featured_client_id,
        },
        "flaw_proof": flaw_proof,
        "delay_chart": delay_chart,
        "strategy_comparison": strategy_comparison,
        "explainability": explainability,
        "clients": clients_records,
    }

    data_path = os.path.join(ARTIFACT_DIR, "default_app_data.json")
    with open(data_path, "w", encoding="utf-8") as f:
        json.dump(app_data, f, separators=(",", ":"))

    print(f"[4/4] Saved artifacts:\n  - {bundle_path}\n  - {data_path}")
    print(f"\nFeatured Silent Revolver ID: {featured_client_id}")
    print("\nHoldout Comparison (n=6,000 | Budget = 100 Calls):")
    for s in strategy_comparison:
        b = s["budgets"]["100"]
        print(
            f"  {s['name']:38s} | AUC={s['roc_auc']:.4f} | Caught={b['defaulters_caught']:2d}/100 "
            f"({b['precision']*100:4.1f}%) | Silent={b['silent_revolvers_caught']:2d} | Exposure={b['exposure_protected']:,.0f}"
        )


if __name__ == "__main__":
    csv_arg = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CSV
    if not os.path.exists(csv_arg):
        print(f"ERROR: Could not find '{csv_arg}'. Place UCI_Credit_Card.csv in the project root.")
        sys.exit(1)
    build_and_export(csv_arg)