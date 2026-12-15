"""Modèles de référence (baseline) : Régression logistique + Random Forest (scikit-learn).

Gestion du déséquilibre, comparée sur les deux modèles :
  none          aucun traitement
  class_weight  pondération des classes (LR : balanced, RF : balanced_subsample)
  undersample   sous-échantillonnage aléatoire de la classe majoritaire (ratio 1:10)
  smote         SMOTE (ratio 1:10)
Les ré-échantillonnages sont dans un `imblearn.Pipeline` : ils ne s'appliquent QU'AU fit,
donc uniquement sur le train. Val et test gardent leur distribution réelle.

Évaluation (jamais l'accuracy) : AUC-PR, ROC-AUC, Precision, Recall, F1 au seuil 0,5 et au seuil
qui maximise le F1 sur la validation (seuil choisi sur val, puis appliqué tel quel au test),
Recall à précision >= 90 %. Tout est enregistré dans MLflow (expérience `baseline-hamza`).

  python -m ml.baseline.train_baseline                         # 16 runs, échantillon de 1 M lignes
  python -m ml.baseline.train_baseline --sample 300000 --models lr --strategies none smote
  MLFLOW_TRACKING_URI=http://localhost:5000 python -m ml.baseline.train_baseline
Sans serveur MLflow joignable, les runs vont dans ./mlruns (voir avec `mlflow ui`).
"""
import argparse, json, os, tempfile, time, urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from common.config import DATA_DIR, MLFLOW_TRACKING_URI
from ml.baseline.features import FEATURE_SETS, to_xy

EXPERIMENT = "baseline-hamza"
SEED = 42
RATIO = 0.1          # minorité / majorité après ré-échantillonnage
COLS = ["step", "type", "amount", "oldbalance_orig", "newbalance_orig", "oldbalance_dest",
        "newbalance_dest", "is_flagged_fraud", "is_fraud"]


def signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def build(model: str, strategy: str) -> Pipeline:
    steps = []
    if strategy == "undersample":
        steps.append(("sampler", RandomUnderSampler(sampling_strategy=RATIO, random_state=SEED)))
    elif strategy == "smote":
        steps.append(("sampler", SMOTE(sampling_strategy=RATIO, k_neighbors=5, random_state=SEED)))
    if model == "lr":
        cw = "balanced" if strategy == "class_weight" else None
        steps += [("log", FunctionTransformer(signed_log)), ("scale", StandardScaler()),
                  ("clf", LogisticRegression(max_iter=2000, class_weight=cw, random_state=SEED))]
    else:
        cw = "balanced_subsample" if strategy == "class_weight" else None
        steps.append(("clf", RandomForestClassifier(n_estimators=100, min_samples_leaf=5,
                                                    max_features="sqrt", class_weight=cw,
                                                    n_jobs=-1, random_state=SEED)))
    return Pipeline(steps)


def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    i = int(np.nanargmax(f1[:-1]))
    return float(thr[i])


def recall_at_precision(y, p, min_precision=0.9):
    prec, rec, _ = precision_recall_curve(y, p)
    ok = prec >= min_precision
    return float(rec[ok].max()) if ok.any() else 0.0


def metrics(y, p, thr, prefix):
    yhat = (p >= thr).astype(int)
    yhat05 = (p >= 0.5).astype(int)
    return {
        f"{prefix}_auc_pr": average_precision_score(y, p),
        f"{prefix}_roc_auc": roc_auc_score(y, p),
        f"{prefix}_precision": precision_score(y, yhat, zero_division=0),
        f"{prefix}_recall": recall_score(y, yhat, zero_division=0),
        f"{prefix}_f1": f1_score(y, yhat, zero_division=0),
        f"{prefix}_precision_at_0.5": precision_score(y, yhat05, zero_division=0),
        f"{prefix}_recall_at_0.5": recall_score(y, yhat05, zero_division=0),
        f"{prefix}_f1_at_0.5": f1_score(y, yhat05, zero_division=0),
        f"{prefix}_recall_at_p90": recall_at_precision(y, p, 0.9),
    }


def pr_figure(curves, title):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (y, p) in curves.items():
        prec, rec, _ = precision_recall_curve(y, p)
        ax.plot(rec, prec, label=f"{name} (AP={average_precision_score(y, p):.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title(title)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.grid(alpha=.3); ax.legend(loc="lower left")
    fig.tight_layout()
    return fig


def setup_mlflow():
    uri = os.getenv("MLFLOW_TRACKING_URI", MLFLOW_TRACKING_URI)
    if uri.startswith("http"):
        try:
            urllib.request.urlopen(uri.rstrip("/") + "/health", timeout=3)
        except Exception:
            print(f"MLflow {uri} injoignable -> enregistrement local dans ./mlruns")
            uri = Path("mlruns").resolve().as_uri()
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(EXPERIMENT)
    return uri


def load(name, sample=None):
    df = pd.read_parquet(Path(DATA_DIR) / f"{name}.parquet", columns=COLS)
    if sample and sample < len(df):   # échantillon stratifié : garde le taux de fraude réel
        df = df.groupby("is_fraud", group_keys=False).sample(frac=sample / len(df), random_state=SEED)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=1_000_000, help="lignes de train (0 = tout)")
    ap.add_argument("--models", nargs="+", default=["lr", "rf"], choices=["lr", "rf"])
    ap.add_argument("--strategies", nargs="+", default=["none", "class_weight", "undersample", "smote"],
                    choices=["none", "class_weight", "undersample", "smote"])
    ap.add_argument("--feature-sets", nargs="+", default=["full", "no_balance"],
                    choices=list(FEATURE_SETS))
    ap.add_argument("--no-log-model", action="store_true", help="n'enregistre pas le modèle (plus rapide)")
    ap.add_argument("--out", default="docs/baseline_results.md")
    a = ap.parse_args()

    uri = setup_mlflow()
    print(f"MLflow : {uri}")
    tr, va, te = load("train", a.sample or None), load("val"), load("test")
    ytr, yva, yte = (d.is_fraud.to_numpy() for d in (tr, va, te))
    print(f"train {len(ytr):,} ({ytr.mean()*100:.3f} % fraude) | val {len(yva):,} "
          f"({yva.mean()*100:.3f} %) | test {len(yte):,} ({yte.mean()*100:.3f} %)")

    rows, curves_val, curves_test = [], {}, {}
    for fs in a.feature_sets:
        Xtr, Xva, Xte = to_xy(tr, fs)[0], to_xy(va, fs)[0], to_xy(te, fs)[0]
        for model in a.models:
            for strat in a.strategies:
                name = f"{model}_{strat}" + ("" if fs == "full" else f"_{fs}")
                pipe = build(model, strat)
                with mlflow.start_run(run_name=name) as run:
                    t0 = time.time()
                    pipe.fit(Xtr, ytr)
                    fit_s = time.time() - t0
                    pva = pipe.predict_proba(Xva)[:, 1]
                    t1 = time.time()
                    pte = pipe.predict_proba(Xte)[:, 1]
                    pred_us = (time.time() - t1) / len(yte) * 1e6
                    thr = best_f1_threshold(yva, pva)
                    m = {**metrics(yva, pva, thr, "val"), **metrics(yte, pte, thr, "test"),
                         "fit_seconds": fit_s, "predict_us_per_tx": pred_us, "threshold": thr}
                    mlflow.log_params({"model": model, "imbalance": strat, "train_rows": len(ytr),
                                       "train_fraud_rate": float(ytr.mean()), "resample_ratio": RATIO,
                                       "feature_set": fs, "features": ",".join(FEATURE_SETS[fs]),
                                       "seed": SEED})
                    mlflow.log_metrics(m)
                    mlflow.set_tags({"owner": "hamza", "stage": "baseline", "dataset": "paysim"})
                    if not a.no_log_model:
                        mlflow.sklearn.log_model(pipe, "model")
                    rows.append({"run": name, "feature_set": fs, "run_id": run.info.run_id, **m})
                    curves_val[name], curves_test[name] = (yva, pva), (yte, pte)
                    print(f"  {name:22s} val AUC-PR={m['val_auc_pr']:.4f} | test AUC-PR={m['test_auc_pr']:.4f} "
                          f"P={m['test_precision']:.3f} R={m['test_recall']:.3f} F1={m['test_f1']:.3f} "
                          f"(seuil {thr:.3f}, fit {fit_s:.0f}s)", flush=True)

    res = pd.DataFrame(rows).sort_values(["feature_set", "val_auc_pr"], ascending=[True, False])
    best = res.sort_values("val_auc_pr", ascending=False).iloc[0]
    # run de synthèse : tableau + courbes PR, pointeur vers le meilleur run
    with mlflow.start_run(run_name="summary"):
        mlflow.set_tags({"owner": "hamza", "stage": "baseline-summary", "best_run": best.run,
                         "best_run_id": best.run_id})
        mlflow.log_metrics({"best_val_auc_pr": best.val_auc_pr, "best_test_auc_pr": best.test_auc_pr})
        with tempfile.TemporaryDirectory() as d:
            res.to_csv(Path(d) / "baseline_results.csv", index=False)
            mlflow.log_artifact(str(Path(d) / "baseline_results.csv"))
        Path("docs/figures").mkdir(parents=True, exist_ok=True)
        for split, cv in (("val", curves_val), ("test", curves_test)):
            for fs in a.feature_sets:
                sub = {k: v for k, v in cv.items() if res.set_index("run").loc[k, "feature_set"] == fs}
                fig = pr_figure(sub, f"Precision-Recall ({split}, features {fs})")
                mlflow.log_figure(fig, f"pr_curves_{split}_{fs}.png")
                fig.savefig(f"docs/figures/baseline_pr_{split}_{fs}.png", dpi=110)
                plt.close(fig)
    write_markdown(res, a, len(ytr), ytr.mean(), Path(a.out))
    Path("docs/baseline_results.json").write_text(
        json.dumps(res.drop(columns=["run_id"]).round(5).to_dict("records"), indent=2), encoding="utf-8")
    print(f"\nMeilleur (AUC-PR val) : {best.run}  ->  {a.out}")


def write_markdown(res, a, n_train, rate, out: Path):
    f = lambda v: f"{v:.3f}"
    lines = [
        "# Baseline : Régression logistique + Random Forest", "",
        f"Train : échantillon stratifié de {n_train:,} lignes ({rate*100:.3f} % de fraude) · "
        "validation et test complets (954 393 lignes chacun), découpage chronologique.",
        "Seuil = celui qui maximise le F1 sur la validation, appliqué tel quel au test. "
        "Ré-échantillonnage au ratio 1:10, sur le train uniquement.", "",
        "Deux jeux de features : `full` = features partagées de `streaming/features.py` (soldes + "
        "incohérences de solde) ; `no_balance` = montant, heure, type, is_flagged_fraud seulement.", "",
        "| Run | AUC-PR val | AUC-PR test | ROC-AUC test | Seuil | Precision test | Recall test | F1 test "
        "| F1 test @0,5 | Recall test @P≥0,9 | Fit (s) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in res.iterrows():
        lines.append(f"| {r['run']} | {f(r['val_auc_pr'])} | {f(r['test_auc_pr'])} | {f(r['test_roc_auc'])} | "
                     f"{f(r['threshold'])} | {f(r['test_precision'])} | {f(r['test_recall'])} | "
                     f"{f(r['test_f1'])} | {f(r['test_f1_at_0.5'])} | {f(r['test_recall_at_p90'])} | "
                     f"{r['fit_seconds']:.0f} |")
    lines += [""] + [f"![PR test {fs}](figures/baseline_pr_test_{fs}.png)"
                     for fs in res.feature_set.unique()] + ["",
              "Généré par `python -m ml.baseline.train_baseline` (runs dans MLflow, expérience "
              f"`{EXPERIMENT}`)."]
    out.parent.mkdir(parents=True, exist_ok=True)
    keep = ""                    # la section « ## Analyse » (rédigée à la main) est conservée
    if out.exists() and "\n## Analyse" in out.read_text(encoding="utf-8"):
        keep = "\n## Analyse" + out.read_text(encoding="utf-8").split("\n## Analyse", 1)[1]
    out.write_text("\n".join(lines) + "\n" + keep, encoding="utf-8")


if __name__ == "__main__":
    main()
