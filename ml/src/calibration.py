"""Calibration des scores (ANALYSE uniquement : le Job 3 utilisera les scores BRUTS).

Platt et isotonique sont ajustés sur tune, puis comparés sur val (log loss, Brier, courbe de fiabilité).
"""
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

EPS = 1e-7


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_platt(raw, y):
    """Platt : régression logistique sur le log-odds du score brut."""
    return LogisticRegression(C=1e6, max_iter=1000).fit(_logit(raw), y)


def apply_platt(model, raw):
    return model.predict_proba(_logit(raw))[:, 1]


def fit_isotonic(raw, y):
    """Isotonique : fonction croissante en escalier, sans hypothèse de forme."""
    return IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(raw, y)


def calibration_metrics(y, p):
    """Log loss et score de Brier (plus bas = mieux)."""
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return {"log_loss": float(log_loss(y, p, labels=[0, 1])), "brier": float(brier_score_loss(y, p))}


def reliability_points(y, p, n_bins: int = 15):
    """Courbe de fiabilité avec des classes de même effectif (indispensable : 0,06 % de fraude)."""
    frac_pos, mean_pred = calibration_curve(y, p, n_bins=n_bins, strategy="quantile")
    return {"score_moyen": mean_pred.tolist(), "taux_fraude_observe": frac_pos.tolist()}
