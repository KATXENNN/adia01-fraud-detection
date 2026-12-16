"""Analyse des features (utilisée par notebooks/02_features.ipynb). Pas d'entraînement de modèle ici.

- stats de base : lignes par split, nuls, min / médiane / max ;
- démarrage à froid : lignes du début de train dont l'historique est incomplet ;
- signal (labels de TRAIN uniquement) : fraude vs non-fraude et AUC-PR d'une feature seule ;
- glissement train -> val -> test SANS labels : % non nul, moyenne, médiane, PSI.
"""
import numpy as np
import pandas as pd
from pyspark.sql import functions as F
from sklearn.metrics import average_precision_score

from ml.src.data import SPLITS, _full_path

FRAUD_TYPES = ["TRANSFER", "CASH_OUT"]         # la fraude n'existe que dans ces deux types
MIN_NONZERO_SHARE = 0.01                       # en dessous : pas de PSI (trop peu de valeurs)
MIN_NONZERO_ROWS = 1000


def load_features(spark, path, cols):
    """Table des features -> pandas (colonnes demandées + split et type)."""
    df = spark.read.format("delta").load(_full_path(path))
    return df.select("transaction_id", "split", "type", *cols).toPandas()


def basic_stats(pdf, cols):
    """Lignes par split, puis nuls / min / médiane / max de chaque feature (toutes les lignes)."""
    counts = pdf["split"].value_counts().reindex(SPLITS).rename("lignes").to_frame()
    stats = pd.DataFrame({"nuls": pdf[cols].isna().sum(), "min": pdf[cols].min(),
                          "mediane": pdf[cols].median(), "max": pdf[cols].max()})
    return counts, stats


def cold_start(spark, features_path, labels):
    """Lignes de train dans la 1re heure / les 24 premières heures : leur historique est incomplet
    (la chronologie commence au début de train)."""
    df = (spark.read.format("delta").load(_full_path(features_path))
               .where(F.col("split") == "train").join(labels, "transaction_id"))
    sec = F.unix_timestamp("event_ts")
    start = df.agg(F.min(sec)).first()[0]
    rows = []
    for name, seconds in [("1re heure", 3600), ("24 premières heures", 86400)]:
        part = df.where(sec < start + seconds)
        r = part.agg(F.count("*").alias("n"), F.sum("is_fraud").alias("f")).first()
        rows.append({"période (début de train)": name, "lignes": r.n, "fraudes": r.f,
                     "% des lignes de train": round(100 * r.n / df.count(), 3)})
    return pd.DataFrame(rows).set_index("période (début de train)")


def _best_auc_pr(y, x):
    """AUC-PR de la feature seule, dans le sens qui l'avantage (élevé = fraude ou bas = fraude)."""
    up, down = average_precision_score(y, x), average_precision_score(y, -x)
    return (up, "élevé = fraude") if up >= down else (down, "bas = fraude")


def signal_table(train_pdf, cols, tx_type):
    """Sur TRAIN, pour un type (TRANSFER ou CASH_OUT) : fraude vs non-fraude pour chaque feature,
    et AUC-PR d'un score = cette feature seule. Référence : AUC-PR d'un score aléatoire = taux de fraude."""
    d = train_pdf[train_pdf["type"] == tx_type]
    y = d["is_fraud"].to_numpy()
    fraud, normal = d[y == 1], d[y == 0]
    rows = []
    for c in cols:
        auc, direction = _best_auc_pr(y, d[c].to_numpy())
        rows.append({"feature": c,
                     "% non nul fraude": round(100 * (fraud[c] != 0).mean(), 2),
                     "% non nul normal": round(100 * (normal[c] != 0).mean(), 2),
                     "médiane fraude": fraud[c].median(), "médiane normal": normal[c].median(),
                     "moyenne fraude": round(fraud[c].mean(), 2),
                     "moyenne normal": round(normal[c].mean(), 2),
                     "AUC-PR": round(auc, 4), "sens": direction})
    out = pd.DataFrame(rows).set_index("feature")
    info = {"type": tx_type, "lignes": len(d), "fraudes": int(y.sum()),
            "taux de fraude (= AUC-PR du hasard)": round(y.mean(), 5)}
    return info, out


def psi(ref, cur):
    """Population Stability Index. Les zéros ont leur propre classe ; les autres classes sont les
    déciles des valeurs NON NULLES de la référence (train). None si trop peu de valeurs non nulles."""
    ref, cur = np.asarray(ref, dtype=float), np.asarray(cur, dtype=float)
    ref_nz = ref[ref != 0]
    if len(ref_nz) < MIN_NONZERO_ROWS or len(ref_nz) / len(ref) < MIN_NONZERO_SHARE:
        return None
    edges = np.unique(np.quantile(ref_nz, np.linspace(0.1, 0.9, 9)))

    def shares(x):
        nz = x[x != 0]
        counts = np.bincount(np.digitize(nz, edges, right=True), minlength=len(edges) + 1)
        all_bins = np.concatenate([[np.sum(x == 0)], counts])        # classe 0 = les zéros
        return np.clip(all_bins / len(x), 1e-4, None)

    p, q = shares(ref), shares(cur)
    return float(np.sum((q - p) * np.log(q / p)))


def shift_table(pdf, cols, types=None):
    """Glissement de chaque feature entre train, val et test (sans labels).
    types=None : toutes les transactions ; sinon seulement ces types (ex. TRANSFER + CASH_OUT)."""
    d = pdf if types is None else pdf[pdf["type"].isin(types)]
    parts = {s: d[d["split"] == s] for s in SPLITS}
    rows = []
    for c in cols:
        row = {"feature": c}
        for s in SPLITS:
            row[f"% non nul {s}"] = round(100 * (parts[s][c] != 0).mean(), 3)
        for s in SPLITS:
            row[f"moyenne {s}"] = round(parts[s][c].mean(), 3)
        for s in SPLITS:
            row[f"médiane {s}"] = round(parts[s][c].median(), 3)
        for s in ["val", "test"]:
            p = psi(parts["train"][c], parts[s][c])
            row[f"PSI {s}"] = None if p is None else round(p, 3)
        rows.append(row)
    return pd.DataFrame(rows).set_index("feature")
