"""Phase 1 (val uniquement, test bloqué) : calibration (analyse), seuils et coût métier pour A et B.

  python -m ml.src.run_thresholds

Écrit models/youssef/thresholds_val.json (hors git). Rien n'est figé ici.
Tous les seuils sont exprimés sur le score BRUT (celui du Job 3).
"""
import json
from pathlib import Path

import numpy as np

from ml.src import calibration as cal
from ml.src import thresholds as th
from ml.src import train as tr
from ml.src.data import get_spark
from ml.src.run_training import score_val

OUT_DIR = Path("models/youssef")
MODELS = {"A": "candidates/A2_sans_fenetres/meta.json", "B": "candidates/B_avec_fenetres/meta.json"}
WORKLOADS = [100, 250, 500, 1000]               # alertes par jour simulé (CRITICAL comprises)
DEFAULT_WORKLOAD = 500
CRITICAL_PRECISION = 0.90
COST_GRID = [10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000]
N_BOOT = 1000


def clean(x):
    """JSON valide : NaN et infini -> null (lisible par le dashboard)."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def threshold_rows(y, s, amounts, table, total, days):
    """Seuils à comparer pour un modèle : équipe, précision, F1, coût minimal, limites de charge."""
    picks = {"équipe 0,5": 0.5, "équipe 0,85": 0.85,
             "rappel max, précision >= 90 % (CRITICAL)": th.pick_recall_at_precision(table, 0.90),
             "rappel max, précision >= 95 %": th.pick_recall_at_precision(table, 0.95),
             "meilleur F1": th.pick_best_f1(table)}
    for c in th.REVIEW_COSTS:
        picks[f"coût minimal, C = {c}"] = th.pick_min_cost(table, total, c)
    for w in WORKLOADS:
        picks[f"charge <= {w} alertes/jour (SUSPECT)"] = th.pick_within_workload(table, w * days)
    rows = []
    for label, thr in picks.items():
        if thr is None:
            rows.append({"regle": label, "seuil": None, "note": "aucun seuil ne respecte la règle"})
        elif np.isinf(thr):
            rows.append({"regle": label, **th.metrics_at(y, s, amounts, np.inf, days), "note": "aucune alerte"})
        else:
            rows.append({"regle": label, **th.metrics_at(y, s, amounts, thr, days)})
    return rows


def cost_curve(table, total, days, y, amounts, types):
    """Seuil de coût minimal selon C, avec la charge correspondante et les deux références."""
    out = []
    for c in COST_GRID:
        t = th.add_cost(table, total, c)
        best = t.loc[t["cout"].idxmin()]
        out.append({"C": c, "seuil": float(best["seuil"]), "alertes_par_jour": float(best["alertes"] / days),
                    "rappel": float(best["rappel"]), "cout": float(best["cout"]),
                    **th.baseline_costs(y, amounts, types, c)})
    return out


def main():
    spark = get_spark("run_thresholds")
    df = tr.load_dataset(spark)                          # train + val ; test refusé
    spark.stop()
    _, tune, _ = tr.split_fit_tune(df[df["split"] == "train"])
    val = df[df["split"] == "val"].reset_index(drop=True)
    days = (val["event_sec"].max() - val["event_sec"].min()) / 86400
    y, amounts, types = val["is_fraud"].to_numpy(), val["amount"].to_numpy(), val["type"].to_numpy()
    total = float(amounts[y == 1].sum())

    results = {"jours_simules_val": days, "fraudes_val": int(y.sum()), "montant_fraude_val": total,
               "hypotheses_cout": th.__doc__, "modeles": {}}
    for name, meta_path in MODELS.items():
        rec = json.loads((OUT_DIR / meta_path).read_text())
        s_tune, s_val = score_val(OUT_DIR, rec, tune), score_val(OUT_DIR, rec, val)

        # calibration : ajustée sur tune, jugée sur val (analyse seulement)
        y_tune = tune["is_fraud"].to_numpy()
        platt, iso = cal.fit_platt(s_tune, y_tune), cal.fit_isotonic(s_tune, y_tune)
        calibrated = {"brut": s_val, "platt": cal.apply_platt(platt, s_val), "isotonique": iso.predict(s_val)}
        calib = {k: {**cal.calibration_metrics(y, p), "fiabilite": cal.reliability_points(y, p)}
                 for k, p in calibrated.items()}

        table = th.threshold_table(y, s_val, amounts)
        results["modeles"][name] = {
            "essai": rec["name"], "calibration": calib,
            "seuils": threshold_rows(y, s_val, amounts, table, total, days),
            "courbe_cout": cost_curve(table, total, days, y, amounts, types)}

        if name == "A":                                  # recommandation pour A uniquement
            crit = th.pick_recall_at_precision(table, CRITICAL_PRECISION)
            susp = th.pick_within_workload(table, DEFAULT_WORKLOAD * days)

            def crit_ok(t):
                m = th.metrics_at(y, s_val, amounts, t, days)
                return m["precision"] >= CRITICAL_PRECISION and m["alertes"] >= th.MIN_ALERTS

            def susp_ok(t):
                return th.metrics_at(y, s_val, amounts, t, days)["alertes_par_jour"] <= DEFAULT_WORKLOAD

            crit_r, crit_mode = th.round_threshold(crit, crit_ok)
            susp_r, susp_mode = th.round_threshold(susp, susp_ok)
            m_crit = th.metrics_at(y, s_val, amounts, crit_r, days)
            m_susp = th.metrics_at(y, s_val, amounts, susp_r, days)
            band = int(((s_val >= susp_r) & (s_val < crit_r)).sum())
            results["recommandation_A"] = {
                "CRITICAL": {"seuil_exact": crit, "seuil": crit_r, "arrondi": crit_mode, **m_crit,
                             **th.bootstrap_precision_recall(y, s_val, crit_r, N_BOOT)},
                "SUSPECT": {"seuil_exact": susp, "seuil": susp_r, "arrondi": susp_mode, **m_susp,
                            **th.bootstrap_precision_recall(y, s_val, susp_r, N_BOOT),
                            "alertes_SUSPECT_seules": band, "alertes_SUSPECT_seules_par_jour": band / days},
                "note": "Les comptes SUSPECT incluent les alertes CRITICAL (score >= seuil SUSPECT)."}
        print(f"{name} terminé", flush=True)

    (OUT_DIR / "thresholds_val.json").write_text(json.dumps(clean(results), indent=1, ensure_ascii=False,
                                                            allow_nan=False))
    print("Terminé :", OUT_DIR / "thresholds_val.json")


if __name__ == "__main__":
    main()
