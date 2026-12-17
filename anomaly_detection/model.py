"""Isolation Forest model wrapper for unsupervised transaction anomaly detection (Task B1).

NOTE: An anomaly detected by Isolation Forest is an unusual statistical pattern —
it is NOT automatically a confirmed fraud.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from anomaly_detection.features import ANOMALY_FEATURE_COLS, build_anomaly_features

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[1] / "models" / "anomaly_detection" / "isolation_forest.joblib"
)


class FraudAnomalyDetector:
    """Unsupervised Isolation Forest pipeline with imputation, scaling, and serialization."""

    def __init__(
        self,
        contamination: float = 0.01,
        n_estimators: int = 150,
        max_samples: int | str = "auto",
        random_state: int = 42,
        n_jobs: int = -1,
    ) -> None:
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.feature_cols = list(ANOMALY_FEATURE_COLS)
        self.pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "iforest",
                    IsolationForest(
                        n_estimators=n_estimators,
                        contamination=contamination,
                        max_samples=max_samples,
                        random_state=random_state,
                        n_jobs=n_jobs,
                    ),
                ),
            ]
        )
        self.metadata: dict[str, Any] = {}

    def fit(self, df: pd.DataFrame) -> "FraudAnomalyDetector":
        """Fit the Isolation Forest strictly unsupervised (ignores any `is_fraud` column)."""
        X = build_anomaly_features(df)
        if X.empty:
            raise ValueError("Cannot train IsolationForest on an empty DataFrame.")
        self.pipeline.fit(X)
        self.metadata = {
            "model_type": "IsolationForest",
            "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "n_train_samples": int(len(X)),
            "n_features": len(self.feature_cols),
            "feature_cols": self.feature_cols,
            "contamination": self.contamination,
            "n_estimators": self.n_estimators,
            "random_state": self.random_state,
        }
        return self

    def score_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of `df` with `anomaly_score` (higher = more anomalous) and `is_anomaly` (0/1)."""
        if df is None or df.empty:
            out = pd.DataFrame() if df is None else df.copy()
            out["anomaly_score"] = pd.Series(dtype=float)
            out["is_anomaly"] = pd.Series(dtype=int)
            out["anomaly_label"] = pd.Series(dtype=str)
            return out

        X = build_anomaly_features(df)
        # decision_function > 0 for inliers, < 0 for outliers -> negate so higher = more anomalous
        raw_decision = self.pipeline.decision_function(X)
        anomaly_scores = -raw_decision
        preds = self.pipeline.predict(X)  # -1 = anomaly, 1 = normal
        is_anomaly = (preds == -1).astype(int)

        out = df.copy()
        out["anomaly_score"] = anomaly_scores.astype(float)
        out["is_anomaly"] = is_anomaly
        out["anomaly_label"] = np.where(is_anomaly == 1, "ANOMALY", "NORMAL")
        return out

    def save(self, path: str | Path = DEFAULT_MODEL_PATH) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "pipeline": self.pipeline,
                "feature_cols": self.feature_cols,
                "metadata": self.metadata,
                "params": {
                    "contamination": self.contamination,
                    "n_estimators": self.n_estimators,
                    "max_samples": self.max_samples,
                    "random_state": self.random_state,
                },
            },
            target,
        )
        meta_file = target.with_suffix(".metadata.json")
        meta_file.write_text(json.dumps(self.metadata, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path = DEFAULT_MODEL_PATH) -> "FraudAnomalyDetector":
        payload = joblib.load(Path(path))
        params = payload.get("params", {})
        detector = cls(
            contamination=params.get("contamination", 0.01),
            n_estimators=params.get("n_estimators", 150),
            max_samples=params.get("max_samples", "auto"),
            random_state=params.get("random_state", 42),
        )
        detector.pipeline = payload["pipeline"]
        detector.feature_cols = payload.get("feature_cols", list(ANOMALY_FEATURE_COLS))
        detector.metadata = payload.get("metadata", {})
        return detector
