"""Lance toute l'étape de modélisation (sans le test) et enregistre les résultats hors de git.

  python -m ml.src.run_training                                    # vrai lancement
  python -m ml.src.run_training --out-dir /tmp/x --sample-frac 0.05 --trials 2 --bootstrap 20  # répétition

Étapes : chargement (train + val) -> coupure fit / tune -> 8 modèles par défaut -> recherche aléatoire
(20 essais x 2 modèles x 2 jeux) -> évaluation sur val (bootstrap) -> 2 candidats -> results.json.
Reprise : chaque essai terminé est écrit sur disque (runs/<nom>.json) ; un relancement le saute.
Les modèles sont entraînés sur fit SEULEMENT (pas de réentraînement sur fit + tune ici).
"""
import argparse
import json
import shutil
import time
import urllib.request
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
import xgboost as xgb

from ml.src import evaluate as ev
from ml.src import train as tr
from ml.src.data import get_spark
from ml.src.features import FEATURE_SETS

EXPERIMENT = "scoring-youssef"
TUNED_SETS = ["no_balance_no_flag", "no_balance_windows"]
LEAK_LIMIT = 0.90                    # au-delà, sans les soldes : fuite probable -> arrêt
HAMZA_VAL = {"no_balance (rf_undersample, meilleure val)": 0.337, "full (rf)": 1.000}


def choose_mlflow(local_dir: str) -> str:
    """Serveur MLflow de l'équipe s'il répond, sinon un dossier local (hors git)."""
    try:
        urllib.request.urlopen("http://localhost:5000/health", timeout=3)
        return "http://localhost:5000"
    except Exception:
        return Path(local_dir).resolve().as_uri()


def sample_for_rehearsal(df, frac: float, seed: int = tr.SEED):
    """Répétition : toutes les fraudes + une fraction des non-fraudes (scores calculables)."""
    keep = (df["is_fraud"] == 1) | (np.random.default_rng(seed).random(len(df)) < frac)
    return df[keep]


def model_file(out_dir: Path, name: str, kind: str, runs_subdir: str = "runs") -> Path:
    return out_dir / runs_subdir / f"{name}.{'xgb.json' if kind == 'xgb' else 'lgb.txt'}"


def run_one(out_dir, name, kind, set_name, params, spw_name, data, context,
            runs_subdir: str = "runs", train_kwargs=None):
    """Entraîne un modèle sur fit, le juge sur tune, l'enregistre (fichier + MLflow + json).
    Si <runs_subdir>/<nom>.json existe déjà, l'essai est sauté (reprise après un arrêt).
    train_kwargs : options de l'entraînement (ex. max_trees, early_stop)."""
    record_path = out_dir / runs_subdir / f"{name}.json"
    if record_path.exists():
        return json.loads(record_path.read_text())
    cols = FEATURE_SETS[set_name]
    X_fit, y_fit = tr.to_matrix(data["fit"], cols)
    X_tune, y_tune = tr.to_matrix(data["tune"], cols)
    t0 = time.time()
    trainer = tr.train_xgb if kind == "xgb" else tr.train_lgb
    model, n_trees = trainer(X_fit, y_fit, X_tune, y_tune, params, **(train_kwargs or {}))
    seconds = time.time() - t0
    tune_ap = tr.auc_pr(y_tune, tr.predict(kind, model, X_tune, n_trees))
    if kind == "xgb":
        model.save_model(model_file(out_dir, name, kind, runs_subdir))
    else:
        model.booster_.save_model(str(model_file(out_dir, name, kind, runs_subdir)))

    record = {"name": name, "kind": kind, "feature_set": set_name, "features": cols,
              "params": params, "spw_name": spw_name, "best_iteration": int(n_trees),
              "tune_auc_pr": tune_ap, "fit_seconds": round(seconds, 1), "runs_subdir": runs_subdir,
              "train_kwargs": train_kwargs or {}, **context}
    with mlflow.start_run(run_name=name):
        mlflow.log_params({"kind": kind, "feature_set": set_name, "n_features": len(cols),
                           "spw_name": spw_name, **(train_kwargs or {}), **{k: round(v, 6) if isinstance(v, float) else v
                                                    for k, v in params.items()}, **context})
        mlflow.log_dict({"features": cols}, "features.json")
        mlflow.log_metrics({"tune_auc_pr": tune_ap, "best_iteration": n_trees,
                            "fit_seconds": seconds})
    record_path.write_text(json.dumps(record, indent=1))      # écrit EN DERNIER = essai terminé
    print(f"{name:40s} tune AUC-PR={tune_ap:.4f} arbres={n_trees} ({seconds:.0f} s)", flush=True)
    if set_name != "full" and tune_ap > LEAK_LIMIT:
        raise SystemExit(f"ARRÊT : {name} dépasse {LEAK_LIMIT} d'AUC-PR sans les soldes -> chercher une fuite")
    return record


def load_model(out_dir, record):
    path = model_file(out_dir, record["name"], record["kind"], record.get("runs_subdir", "runs"))
    if record["kind"] == "xgb":
        m = xgb.XGBClassifier()
        m.load_model(path)
        return m
    return lgb.Booster(model_file=str(path))


def score_val(out_dir, record, val):
    X, _ = tr.to_matrix(val, record["features"])
    model = load_model(out_dir, record)
    if record["kind"] == "xgb":
        return tr.predict("xgb", model, X, record["best_iteration"])
    return model.predict(X, num_iteration=record["best_iteration"])   # Booster : déjà une probabilité


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="models/youssef")
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--sample-frac", type=float, default=0.0, help="répétition uniquement")
    ap.add_argument("--mlflow-dir", default="mlruns", help="dossier local si le serveur ne répond pas")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    (out_dir / "runs").mkdir(parents=True, exist_ok=True)

    uri = choose_mlflow(args.mlflow_dir)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(EXPERIMENT)
    print(f"MLflow : {uri} (expérience {EXPERIMENT}) | threads : {tr.N_THREADS}", flush=True)

    # 1. données (train + val uniquement)
    spark = get_spark("run_training")
    df = tr.load_dataset(spark)
    spark.stop()
    if args.sample_frac:
        df = sample_for_rehearsal(df, args.sample_frac)
    fit, tune, cut_sec = tr.split_fit_tune(df[df["split"] == "train"])
    val = df[df["split"] == "val"].reset_index(drop=True)
    data = {"fit": fit, "tune": tune}
    split_info = {p: {"lignes": len(d), "fraudes": int(d["is_fraud"].sum())}
                  for p, d in [("fit", fit), ("tune", tune), ("val", val)]}
    split_info["coupure_utc"] = pd.Timestamp(cut_sec, unit="s").strftime("%Y-%m-%d %H:%M:%S")
    print(json.dumps(split_info, ensure_ascii=False), flush=True)
    spw = tr.spw_options(fit["is_fraud"].to_numpy())
    context = {"seed": tr.SEED, "n_threads": tr.N_THREADS, "fit_cut_sec": cut_sec,
               "source_version": int(df["source_version"].iloc[0]),
               "n_fit": len(fit), "n_tune": len(tune), "sample_frac": args.sample_frac}

    # 2. modèles par défaut, 4 jeux de features
    records = {}
    for kind in ["xgb", "lgb"]:
        for set_name in FEATURE_SETS:
            name = f"default_{kind}_{set_name}"
            records[name] = run_one(out_dir, name, kind, set_name, {}, "défaut", data, context)

    # 3. recherche aléatoire (mêmes essais pour les deux jeux)
    best = {}
    for kind in ["xgb", "lgb"]:
        trials = tr.make_trials(kind, args.trials, spw)
        for set_name in TUNED_SETS:
            runs = [run_one(out_dir, f"tune_{kind}_{set_name}_{k:02d}", kind, set_name, p, s,
                            data, context) for k, (s, p) in enumerate(trials)]
            best[f"tuned_{kind}_{set_name}"] = max(runs, key=lambda r: r["tune_auc_pr"])

    # 4. évaluation sur val
    evaluated = {**records, **best}
    scores = pd.DataFrame({"transaction_id": val["transaction_id"], "type": val["type"],
                           "is_fraud": val["is_fraud"]})
    for name, rec in evaluated.items():
        scores[name] = score_val(out_dir, rec, val)
        rec_val = tr.auc_pr(val["is_fraud"], scores[name])
        if rec["feature_set"] != "full" and rec_val > LEAK_LIMIT:
            raise SystemExit(f"ARRÊT : {name} dépasse {LEAK_LIMIT} d'AUC-PR sur val -> chercher une fuite")
    scores.to_parquet(out_dir / "val_scores.parquet", index=False)

    boot = ev.bootstrap(val["is_fraud"], {n: scores[n] for n in best}, args.bootstrap)
    table = []
    for name, rec in evaluated.items():
        row = {"modele": name, "type_modele": rec["kind"], "jeu": rec["feature_set"],
               "tune_auc_pr": rec["tune_auc_pr"], "val_auc_pr": tr.auc_pr(val["is_fraud"], scores[name]),
               "best_iteration": rec["best_iteration"], "spw": rec["spw_name"],
               **{f"val_{t}": v for t, v in ev.auc_pr_by_type(scores, name).items()}}
        if name in boot:
            row["ic95_bas"], row["ic95_haut"] = ev.interval(boot[name])
            row["params"] = rec["params"]
            row["bords"] = tr.edge_flags(rec["kind"], rec["params"])
        table.append(row)
    paired = {kind: ev.paired_difference(boot[f"tuned_{kind}_no_balance_windows"],
                                         boot[f"tuned_{kind}_no_balance_no_flag"])
              for kind in ["xgb", "lgb"]}

    # 5. deux candidats (choisis sur val) : sans fenêtres / avec fenêtres
    val_ap = {r["modele"]: r["val_auc_pr"] for r in table}
    cand = {"A_sans_fenetres": max([f"tuned_{k}_no_balance_no_flag" for k in ["xgb", "lgb"]], key=val_ap.get),
            "B_avec_fenetres": max([f"tuned_{k}_no_balance_windows" for k in ["xgb", "lgb"]], key=val_ap.get)}
    for label, name in cand.items():
        rec = best[name]
        dest = out_dir / "candidates" / label
        dest.mkdir(parents=True, exist_ok=True)
        src = model_file(out_dir, rec["name"], rec["kind"], rec.get("runs_subdir", "runs"))
        shutil.copy(src, dest / src.name)
        (dest / "meta.json").write_text(json.dumps({**rec, "val_auc_pr": val_ap[name]}, indent=1))
        with mlflow.start_run(run_name=f"candidat_{label}"):
            mlflow.log_params({"kind": rec["kind"], "feature_set": rec["feature_set"],
                               "trial": rec["name"], "spw_name": rec["spw_name"], **context})
            mlflow.log_dict({"features": rec["features"]}, "features.json")
            mlflow.log_metrics({"tune_auc_pr": rec["tune_auc_pr"], "val_auc_pr": val_ap[name],
                                "best_iteration": rec["best_iteration"]})
            mlflow.log_artifact(str(src))

    results = {"split": split_info, "spw_options": spw, "context": context, "table": table,
               "paired_windows_minus_no_windows": paired, "candidates": cand,
               "val_fraud_rate": float(val["is_fraud"].mean()), "hamza_val": HAMZA_VAL,
               "n_bootstrap": args.bootstrap, "mlflow_uri": uri}
    (out_dir / "results.json").write_text(json.dumps(results, indent=1, ensure_ascii=False))
    print("Terminé :", out_dir / "results.json", flush=True)


if __name__ == "__main__":
    main()
