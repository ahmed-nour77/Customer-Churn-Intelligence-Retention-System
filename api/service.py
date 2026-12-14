"""
Prediction logic behind the API (no web code here, so it can be tested on its own):
    python api/service.py

The model comes from models/churn_model.joblib (written by src/train.py), or, if the
environment variable MODEL_SOURCE=mlflow is set, from the MLflow Model Registry
(model "churn-model", alias "champion", registered by src/track_mlflow.py).
"""
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "dashboard"))
from datastore import risk_reasons  # noqa: E402
from features import FEATURES  # noqa: E402

MODEL_PATH = ROOT / "models" / "churn_model.joblib"
SCORING_PATH = ROOT / "data" / "processed" / "model" / "scoring.csv"
CUSTOMERS_PATH = ROOT / "data" / "processed" / "customers.csv"
MLFLOW_DB = ROOT / "mlflow.db"
OUTPUTS = ROOT / "outputs"
TEST_PATH = ROOT / "data" / "processed" / "model" / "test.csv"


class ChurnService:
    def __init__(self, source=None):
        self.source = (source or os.getenv("MODEL_SOURCE", "joblib")).lower()
        bundle = joblib.load(MODEL_PATH)       # threshold, tier cutoffs and metadata live here
        self.threshold = float(bundle["threshold"])
        self.cutoffs = {k: float(v) for k, v in bundle["tier_cutoffs"].items()}
        self.model_name = bundle["model_name"]
        self.snapshots = [str(s) for s in bundle["trained_on_snapshots"]]
        if self.source == "mlflow":
            import mlflow
            mlflow.set_tracking_uri("sqlite:///" + MLFLOW_DB.as_posix())
            self.pipeline = mlflow.sklearn.load_model("models:/churn-model@champion")
            self.source = "mlflow: models:/churn-model@champion"
        else:
            self.pipeline = bundle["pipeline"]
            self.source = f"joblib: {MODEL_PATH.relative_to(ROOT).as_posix()}"

        # today's active customers (latest snapshot), for lookups by customer_id.
        # Optional: on a server that only has the model, the prediction form still works.
        if SCORING_PATH.exists():
            self.current = pd.read_csv(SCORING_PATH).set_index("customer_id")
            self.current_scored = self._score(self.current).sort_values("churn_probability", ascending=False)
        else:
            self.current = pd.DataFrame(columns=FEATURES)
            self.current_scored = pd.DataFrame(columns=["churn_probability", "will_churn", "risk_tier", "reasons"])
        if CUSTOMERS_PATH.exists():
            self.names = pd.read_csv(CUSTOMERS_PATH, usecols=["customer_id", "full_name"]).set_index("customer_id")["full_name"]
        else:
            self.names = pd.Series(dtype=str)

    # ------------------------------------------------------------ core
    def _tier(self, p):
        return np.select([p >= self.cutoffs["high"], p >= self.cutoffs["medium"]], ["High", "Medium"], "Low")

    def _score(self, df):
        X = df[FEATURES].astype({c: float for c in ["avg_resolution_hours_90d", "satisfaction_90d"]})
        p = self.pipeline.predict_proba(X)[:, 1].astype(float)   # XGBoost returns float32
        out = pd.DataFrame(index=df.index)
        out["churn_probability"] = p.round(4)
        out["will_churn"] = p >= self.threshold
        out["risk_tier"] = self._tier(p)
        out["reasons"] = [[r for r in risk_reasons(row).split(", ") if r != "-"]
                          for _, row in df.iterrows()]
        return out

    def _records(self, scored):
        recs = []
        for cid, row in scored.iterrows():
            recs.append({"customer_id": cid if isinstance(cid, str) else None,
                         "name": self.names.get(cid) if isinstance(cid, str) else None,
                         "churn_probability": float(row["churn_probability"]),
                         "will_churn": bool(row["will_churn"]), "risk_tier": str(row["risk_tier"]),
                         "reasons": row["reasons"]})
        return recs

    # ------------------------------------------------------------ public
    def predict(self, features: list[dict]):
        """Score new feature rows (e.g. sent by another system)."""
        df = pd.DataFrame(features)
        df = df.reindex(columns=FEATURES)
        return self._records(self._score(df))

    def customer(self, customer_id: str):
        cid = customer_id.strip().upper()
        if cid not in self.current_scored.index:
            return None
        return self._records(self.current_scored.loc[[cid]])[0]

    def at_risk(self, tier="High", limit=20):
        s = self.current_scored
        if tier:
            s = s[s["risk_tier"] == tier]
        return self._records(s.head(limit))

    def features_of(self, customer_id: str):
        """The 34 model features of an active customer as of today (to prefill the simulator)."""
        cid = customer_id.strip().upper()
        if cid not in self.current.index:
            return None
        row = self.current.loc[cid, FEATURES]
        feats = {k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)) for k, v in row.items()}
        return {"customer": self.customer(cid), "features": feats}

    def insights(self):
        """Headline numbers and chart data for the website (computed once, then cached)."""
        if getattr(self, "_insights", None) is None:
            import datastore as ds
            d = ds.load()
            c, usage = d["customers"], d["usage"]
            k = ds.kpis(c, usage)
            trend = ds.monthly_trend(c, usage)
            by = {}
            for col in ["contract_type", "customer_type", "plan_type", "acquisition_channel"]:
                g = ds.churn_by(c, col)
                by[col] = [{"group": str(r[col]), "rate": round(float(r["rate"]), 4),
                            "customers": int(r["customers"])} for _, r in g.iterrows()]
            tb = ds.tenure_buckets(c)
            tiers = self.current_scored["risk_tier"].value_counts()
            self._insights = {
                "kpis": {"customers": int(k["customers"]), "active": int(k["active"]),
                         "churned": int(k["churned"]), "churn_rate": round(float(k["churn_rate"]), 4),
                         "active_mrr": round(float(k["active_mrr"]), 0)},
                "trend": [{"month": r["month"], "rate": round(float(r["rate"]), 4)} for _, r in trend.iterrows()],
                "events": [{"start": a, "end": b, "label": l} for a, b, l in ds.EVENTS],
                "by": by,
                "tenure": [{"group": str(r["tenure"]), "rate": round(float(r["rate"]), 4),
                            "customers": int(r["customers"])} for _, r in tb.iterrows()],
                "risk_tiers": {t: int(tiers.get(t, 0)) for t in ["High", "Medium", "Low"]},
            }
        return self._insights

    def model_report(self):
        """Model comparison, baseline accuracy and feature importance for the website."""
        report = {"model_name": self.model_name, "decision_threshold": self.threshold, "models": [],
                  "baseline_accuracy": None, "importance": []}
        comp_path = OUTPUTS / "model_comparison.csv"
        if comp_path.exists():
            comp = pd.read_csv(comp_path)
            cols = ["model", "valid_pr_auc", "test_pr_auc", "test_roc_auc", "test_accuracy",
                    "test_precision", "test_recall", "test_recall_top10"]
            comp = comp[[c for c in cols if c in comp.columns]]
            report["models"] = [{k: (round(float(v), 4) if k != "model" else v) for k, v in r.items()}
                                for r in comp.to_dict("records")]
        if TEST_PATH.exists():
            y = pd.read_csv(TEST_PATH, usecols=["churn_90d"])["churn_90d"]
            report["baseline_accuracy"] = round(float(1 - y.mean()), 4)
        imp_path = OUTPUTS / "feature_importance.csv"
        if imp_path.exists():
            imp = pd.read_csv(imp_path).head(12)
            report["importance"] = [{"feature": r["feature"], "importance": round(float(r["importance"]), 4)}
                                    for _, r in imp.iterrows()]
        return report

    def info(self):
        return {"model_name": self.model_name, "source": self.source, "decision_threshold": self.threshold,
                "tier_cutoffs": self.cutoffs, "trained_on_snapshots": self.snapshots,
                "n_features": len(FEATURES), "features": FEATURES}


if __name__ == "__main__":
    svc = ChurnService()
    print(svc.info()["model_name"], "|", svc.source, "| threshold", round(svc.threshold, 3))
    print(svc.customer("C17541"))
    print(svc.customer("c00001"))
    print(svc.customer("X999"))
    print([r["customer_id"] for r in svc.at_risk("High", 5)])
    from schemas import EXAMPLE, CustomerFeatures
    ex = CustomerFeatures(**EXAMPLE).model_dump()
    print(svc.predict([ex]))
    ex2 = dict(ex, contract_type="Annual", tenure_months=30, failed_payments_90d=0, auto_renew=1,
               months_to_renewal=6, hours_3m=12, active_days_3m=20, satisfaction_90d=4.5)
    print(svc.predict([ex2]))
