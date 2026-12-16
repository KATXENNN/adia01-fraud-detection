"""Entraînement XGBoost / LightGBM sur les features (pas de choix de seuil, pas de SHAP ici).

Usage strict des données :
  - train est coupé dans le temps : 85 % les plus anciens = fit (apprentissage),
    15 % les plus récents = tune (early stopping + choix des hyperparamètres) ;
  - val sert seulement à comparer les jeux de features et les modèles ;
  - test est BLOQUÉ : load_dataset refuse de le charger.
Métrique : AUC-PR (average precision). Graine fixe.
"""
import os

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from pyspark.sql import functions as F
from sklearn.metrics import average_precision_score

from ml.src.build_features import FEATURES_PATH
from ml.src.data import GROUND_TRUTH_PATH, _full_path, load_labels
from ml.src.features import FULL, WINDOW_COLS

SEED = 42
ALLOWED_SPLITS = ("train", "val")             # test n'est jamais chargé dans cette étape
FIT_SHARE = 0.85
MAX_TREES = 1000
EARLY_STOP = 50                               # arrêt après 50 arbres sans gain d'AUC-PR sur tune
N_THREADS = int(os.getenv("N_THREADS", os.cpu_count()))
FEATURE_COLS_ALL = FULL + WINDOW_COLS
NOT_FEATURES = {"is_fraud", "transaction_id", "split", "type", "event_sec", "source_version"}

# Espace de recherche (bornes utilisées aussi pour signaler un meilleur paramètre « au bord »)
SEARCH_SPACE = {
    "xgb": {"max_depth": ("int", 3, 10), "learning_rate": ("log", 0.02, 0.3),
            "min_child_weight": ("choice", [1, 5, 10, 50]), "subsample": ("float", 0.6, 1.0),
            "colsample_bytree": ("float", 0.5, 1.0), "reg_lambda": ("log", 0.1, 10.0)},
    "lgb": {"num_leaves": ("choice", [15, 31, 63, 127]), "learning_rate": ("log", 0.02, 0.3),
            "min_child_samples": ("choice", [20, 50, 100, 500]), "subsample": ("float", 0.6, 1.0),
            "colsample_bytree": ("float", 0.5, 1.0), "reg_lambda": ("log", 0.1, 10.0)},
}


# ---------- données ----------

def check_no_test(splits):
    """Bloque tout split autre que train et val."""
    bad = [s for s in splits if s not in ALLOWED_SPLITS]
    if bad:
        raise ValueError(f"split interdit dans cette étape : {bad} (le test reste bloqué)")


def load_dataset(spark, splits=ALLOWED_SPLITS, features_path: str = FEATURES_PATH,
                 ground_truth_path: str = GROUND_TRUTH_PATH):
    """Features + is_fraud (jointure sur transaction_id) -> pandas. Refuse le test."""
    check_no_test(splits)
    feats = (spark.read.format("delta").load(_full_path(features_path))
                  .where(F.col("split").isin(list(splits))))
    cols = [F.col(c).cast("float").alias(c) for c in FEATURE_COLS_ALL]
    pdf = (feats.select("transaction_id", "split", "type", "source_version",
                        F.unix_timestamp("event_ts").alias("event_sec"), *cols)
                .join(load_labels(spark, ground_truth_path), "transaction_id")
                .toPandas())
    if not set(pdf["split"].unique()) <= set(splits):           # double vérification
        raise RuntimeError("une ligne d'un split interdit a été chargée")
    return pdf


def split_fit_tune(train_df, share: float = FIT_SHARE):
    """Coupe train dans le temps : fit = avant la seconde de coupure, tune = à partir d'elle.
    Une même seconde n'est jamais partagée entre fit et tune."""
    d = train_df.sort_values(["event_sec", "transaction_id"], kind="mergesort").reset_index(drop=True)
    cut_sec = int(d["event_sec"].iloc[int(len(d) * share)])
    return d[d["event_sec"] < cut_sec], d[d["event_sec"] >= cut_sec], cut_sec


def to_matrix(df, cols):
    """X = uniquement les colonnes de features demandées ; y = is_fraud."""
    forbidden = NOT_FEATURES.intersection(cols)
    if forbidden:
        raise ValueError(f"colonnes interdites dans les features : {sorted(forbidden)}")
    return df[list(cols)].astype("float32"), df["is_fraud"].to_numpy(dtype="int8")


def spw_options(y_fit):
    """Trois valeurs de scale_pos_weight, calculées sur fit seulement : 1, racine(neg/pos), neg/pos."""
    pos = int(y_fit.sum())
    ratio = (len(y_fit) - pos) / pos
    return {"1": 1.0, "sqrt": float(np.sqrt(ratio)), "ratio": float(ratio)}


# ---------- modèles ----------

def train_xgb(X_fit, y_fit, X_tune, y_tune, params=None, seed: int = SEED):
    """XGBoost, arrêt précoce sur l'AUC-PR de tune. Renvoie (modèle, nb d'arbres retenus)."""
    model = xgb.XGBClassifier(n_estimators=MAX_TREES, tree_method="hist", eval_metric="aucpr",
                              early_stopping_rounds=EARLY_STOP, random_state=seed,
                              n_jobs=N_THREADS, **(params or {}))
    model.fit(X_fit, y_fit, eval_set=[(X_tune, y_tune)], verbose=False)
    return model, model.best_iteration + 1          # best_iteration commence à 0


def train_lgb(X_fit, y_fit, X_tune, y_tune, params=None, seed: int = SEED):
    """LightGBM, arrêt précoce UNIQUEMENT sur average_precision (pas de binary_logloss).
    Options déterministes : même graine + même nombre de threads = même résultat."""
    model = lgb.LGBMClassifier(n_estimators=MAX_TREES, metric="average_precision",
                               random_state=seed, n_jobs=N_THREADS, deterministic=True,
                               force_row_wise=True, verbose=-1, **(params or {}))
    model.fit(X_fit, y_fit, eval_set=[(X_tune, y_tune)],
              callbacks=[lgb.early_stopping(EARLY_STOP, first_metric_only=True, verbose=False)])
    monitored = list(model.evals_result_["valid_0"].keys())
    if monitored != ["average_precision"]:
        raise RuntimeError(f"métriques surveillées inattendues : {monitored}")
    return model, model.best_iteration_             # best_iteration_ commence à 1


def predict(kind: str, model, X, n_trees: int):
    """Probabilité de fraude avec EXACTEMENT les n_trees meilleurs arbres (meilleure itération)."""
    if kind == "xgb":
        return model.predict_proba(X, iteration_range=(0, n_trees))[:, 1]
    return model.predict_proba(X, num_iteration=n_trees)[:, 1]


def auc_pr(y, scores) -> float:
    return float(average_precision_score(y, scores))


# ---------- recherche aléatoire ----------

def _draw(rng, spec):
    kind = spec[0]
    if kind == "int":
        return int(rng.integers(spec[1], spec[2] + 1))
    if kind == "float":
        return float(rng.uniform(spec[1], spec[2]))
    if kind == "log":
        return float(np.exp(rng.uniform(np.log(spec[1]), np.log(spec[2]))))
    return spec[1][int(rng.integers(len(spec[1])))]


def make_trials(kind: str, n: int, spw: dict, seed: int = SEED):
    """n jeux d'hyperparamètres tirés au hasard (graine fixe). Les mêmes essais servent aux deux
    jeux de features, pour une comparaison équitable."""
    rng = np.random.default_rng(seed)
    trials = []
    for _ in range(n):
        p = {name: _draw(rng, spec) for name, spec in SEARCH_SPACE[kind].items()}
        spw_name = ["1", "sqrt", "ratio"][int(rng.integers(3))]
        p["scale_pos_weight"] = spw[spw_name]
        if kind == "lgb":
            p["subsample_freq"] = 1                  # sinon subsample est ignoré par LightGBM
        trials.append((spw_name, p))
    return trials


def edge_flags(kind: str, params: dict):
    """Paramètres choisis au bord de leur plage (5 % de la largeur, en échelle log si besoin)."""
    flags = []
    for name, spec in SEARCH_SPACE[kind].items():
        v = params[name]
        if spec[0] == "choice":
            if v in (spec[1][0], spec[1][-1]):
                flags.append(f"{name}={v} (extrémité des choix)")
            continue
        lo, hi = spec[1], spec[2]
        if spec[0] == "log":
            v, lo, hi = np.log(v), np.log(lo), np.log(hi)
        if (v - lo) < 0.05 * (hi - lo) or (hi - v) < 0.05 * (hi - lo):
            flags.append(f"{name}={params[name]:.4g} (bord de [{spec[1]}, {spec[2]}])")
    return flags
