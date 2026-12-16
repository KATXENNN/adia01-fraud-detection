"""Remplacement du candidat A (2 arbres seulement : scores trop grossiers pour poser des seuils).

  python -m ml.src.refine_candidate_a

1. Diagnostic des candidats A et B actuels (forme des scores sur val, AUC-PR de tune selon le nombre
   d'arbres pour A).
2. Recherche complémentaire : XGBoost, NO_BALANCE_NO_FLAG, 30 essais (graine 42), scale_pos_weight = 1,
   jusqu'à 2000 arbres, patience 200. Essais enregistrés à part (models/youssef/runs_v2/).
3. Règle de choix fixée à l'avance, sur tune uniquement : essais XGBoost NO_BALANCE_NO_FLAG (anciens et
   nouveaux) à moins de 0,01 de la meilleure AUC-PR de tune ET avec au moins 50 arbres ; on prend le meilleur.
   Si aucun ne convient : arrêt.
4. Seulement ensuite : le nouveau A est scoré UNE fois sur val (AUC-PR, IC 95 %, par type, bootstrap
   apparié contre l'ancien A et contre B).
5. Nouveau A enregistré dans candidates/A2_sans_fenetres (l'ancien A est conservé).
Le test reste bloqué (load_dataset le refuse).
"""
import argparse
import json
import shutil
from pathlib import Path

import mlflow
import pandas as pd

from ml.src import evaluate as ev
from ml.src import train as tr
from ml.src.data import get_spark
from ml.src.features import FEATURE_SETS
from ml.src.run_training import EXPERIMENT, choose_mlflow, load_model, model_file, run_one, score_val

SET_NAME = "no_balance_no_flag"
V2_TRAIN = {"max_trees": 2000, "early_stop": 200}
TOL, MIN_TREES = 0.01, 50


def read_records(folder: Path, prefix: str):
    """Fiches d'essais (json) d'un dossier, sans les fichiers de modèles (*.xgb.json)."""
    return [json.loads(f.read_text()) for f in sorted(folder.glob(f"{prefix}*.json"))
            if not f.name.endswith(".xgb.json")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="models/youssef")
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--mlflow-dir", default="mlruns")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    (out_dir / "runs_v2").mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(choose_mlflow(args.mlflow_dir))
    mlflow.set_experiment(EXPERIMENT)

    spark = get_spark("refine_candidate_a")
    df = tr.load_dataset(spark)                         # train + val, test refusé
    spark.stop()
    fit, tune, cut_sec = tr.split_fit_tune(df[df["split"] == "train"])
    val = df[df["split"] == "val"].reset_index(drop=True)
    data = {"fit": fit, "tune": tune}
    context = {"seed": tr.SEED, "n_threads": tr.N_THREADS, "fit_cut_sec": cut_sec,
               "source_version": int(df["source_version"].iloc[0]),
               "n_fit": len(fit), "n_tune": len(tune), "search": "v2"}

    # 1. diagnostic des candidats actuels
    old_a = json.loads((out_dir / "candidates/A_sans_fenetres/meta.json").read_text())
    cand_b = json.loads((out_dir / "candidates/B_avec_fenetres/meta.json").read_text())
    scores = pd.DataFrame({"transaction_id": val["transaction_id"], "type": val["type"],
                           "is_fraud": val["is_fraud"]})
    scores["A_ancien"] = score_val(out_dir, old_a, val)
    scores["B"] = score_val(out_dir, cand_b, val)
    diag = {n: ev.score_summary(scores[n], scores["is_fraud"]) for n in ["A_ancien", "B"]}
    model_a = load_model(out_dir, old_a)
    X_tune, y_tune = tr.to_matrix(tune, old_a["features"])
    built = model_a.get_booster().num_boosted_rounds()
    curve_a = tr.tune_curve(model_a, X_tune, y_tune, built)
    print("Diagnostic :", json.dumps(diag, indent=1), flush=True)

    # 2. recherche complémentaire (essais à part, reprise possible)
    new = [run_one(out_dir, f"tune2_xgb_{SET_NAME}_{k:02d}", "xgb", SET_NAME, p, s, data, context,
                   runs_subdir="runs_v2", train_kwargs=V2_TRAIN)
           for k, (s, p) in enumerate(tr.make_trials("xgb_v2", args.trials, {"1": 1.0}))]

    # 3. règle de choix, sur tune uniquement
    old = read_records(out_dir / "runs", f"tune_xgb_{SET_NAME}_")
    pool = old + new
    chosen, eligible = tr.select_candidate(pool, TOL, MIN_TREES)
    if chosen is None:
        closest = sorted(pool, key=lambda r: -r["tune_auc_pr"])[:10]
        for r in closest:
            print(f"{r['name']:38s} tune={r['tune_auc_pr']:.4f} arbres={r['best_iteration']}")
        raise SystemExit("ARRÊT : aucun essai ne respecte la règle (voir les plus proches ci-dessus)")
    print(f"Nouveau A (choisi sur tune) : {chosen['name']} tune={chosen['tune_auc_pr']:.4f} "
          f"arbres={chosen['best_iteration']}", flush=True)

    # 4. une seule évaluation du nouveau A sur val
    scores["A_nouveau"] = score_val(out_dir, chosen, val)
    diag["A_nouveau"] = ev.score_summary(scores["A_nouveau"], scores["is_fraud"])
    boot = ev.bootstrap(val["is_fraud"], {n: scores[n] for n in ["A_nouveau", "A_ancien", "B"]},
                        args.bootstrap)
    val_ap = {n: tr.auc_pr(val["is_fraud"], scores[n]) for n in ["A_nouveau", "A_ancien", "B"]}
    space = "xgb_v2" if chosen.get("runs_subdir") == "runs_v2" else "xgb"
    results = {
        "diagnostic": diag, "courbe_tune_A_ancien": curve_a, "arbres_construits_A_ancien": built,
        "regle": {"tolerance": TOL, "arbres_min": MIN_TREES, "meilleure_tune": max(r["tune_auc_pr"] for r in pool),
                  "eligibles": [(r["name"], r["tune_auc_pr"], r["best_iteration"]) for r in eligible]},
        "nouveaux_essais": [(r["name"], r["tune_auc_pr"], r["best_iteration"]) for r in new],
        "A_nouveau": {"nom": chosen["name"], "params": chosen["params"], "arbres": chosen["best_iteration"],
                      "tune_auc_pr": chosen["tune_auc_pr"], "val_auc_pr": val_ap["A_nouveau"],
                      "ic95": ev.interval(boot["A_nouveau"]),
                      "par_type": ev.auc_pr_by_type(scores, "A_nouveau"),
                      "au_bord": tr.edge_flags(space, chosen["params"])},
        "val_auc_pr": val_ap,
        "ic95": {n: ev.interval(b) for n, b in boot.items()},
        "apparie_A_nouveau_moins_A_ancien": ev.paired_difference(boot["A_nouveau"], boot["A_ancien"]),
        "apparie_A_nouveau_moins_B": ev.paired_difference(boot["A_nouveau"], boot["B"]),
        "n_bootstrap": args.bootstrap, "val_fraud_rate": float(val["is_fraud"].mean()),
    }
    (out_dir / "refine_results.json").write_text(json.dumps(results, indent=1, ensure_ascii=False))
    scores.to_parquet(out_dir / "val_scores_a2.parquet", index=False)

    # 5. enregistrement du nouveau A (l'ancien est conservé)
    dest = out_dir / "candidates" / "A2_sans_fenetres"
    dest.mkdir(parents=True, exist_ok=True)
    src = model_file(out_dir, chosen["name"], "xgb", chosen.get("runs_subdir", "runs"))
    shutil.copy(src, dest / src.name)
    (dest / "meta.json").write_text(json.dumps({**chosen, "val_auc_pr": val_ap["A_nouveau"]}, indent=1))
    with mlflow.start_run(run_name="candidat_A2_sans_fenetres"):
        mlflow.log_params({"kind": "xgb", "feature_set": SET_NAME, "trial": chosen["name"],
                           "selection": f"tune >= meilleur - {TOL} et arbres >= {MIN_TREES}", **context})
        mlflow.log_dict({"features": FEATURE_SETS[SET_NAME]}, "features.json")
        mlflow.log_metrics({"tune_auc_pr": chosen["tune_auc_pr"], "val_auc_pr": val_ap["A_nouveau"],
                            "best_iteration": chosen["best_iteration"]})
        mlflow.log_artifact(str(src))
    print("Terminé :", out_dir / "refine_results.json", flush=True)


if __name__ == "__main__":
    main()
