"""Tests du gel et du verrou de l'évaluation finale (sans Spark, sans charger test)."""
import hashlib
import json

import numpy as np
import pytest

from ml.src import evaluate_test as et
from ml.src import freeze as fr


def make_frozen(tmp_path, clean_tree=True):
    """Gel minimal : un modèle, un fichier dont l'empreinte est juste."""
    model_file = tmp_path / "modele.xgb.json"
    model_file.write_text("contenu du modèle")
    return {"arbre_propre": clean_tree,
            "modeles": {"A": {"sha256": {str(model_file): fr.sha256_file(model_file)}}}}, model_file


def test_sha256_file(tmp_path):
    f = tmp_path / "x.txt"
    f.write_bytes(b"abc")
    assert fr.sha256_file(f) == hashlib.sha256(b"abc").hexdigest()


def test_lock_ok(tmp_path):
    frozen, _ = make_frozen(tmp_path)
    assert et.lock_problems(frozen, tmp_path / "test_results.json", final=True, tree_clean=True) == []


def test_lock_refuses_existing_results(tmp_path):
    frozen, _ = make_frozen(tmp_path)
    results = tmp_path / "test_results.json"
    results.write_text("{}")
    problems = et.lock_problems(frozen, results, final=True, tree_clean=True)
    assert len(problems) == 1 and "existe déjà" in problems[0]


def test_lock_refuses_dirty_tree_and_dirty_freeze(tmp_path):
    frozen, _ = make_frozen(tmp_path, clean_tree=False)
    problems = et.lock_problems(frozen, tmp_path / "r.json", final=True, tree_clean=False)
    assert len(problems) == 2
    # en répétition (final=False), l'état git n'est pas vérifié
    assert et.lock_problems(frozen, tmp_path / "r.json", final=False, tree_clean=False) == []


def test_lock_refuses_hash_mismatch_and_missing_file(tmp_path):
    frozen, model_file = make_frozen(tmp_path)
    model_file.write_text("modèle modifié après le gel")
    problems = et.lock_problems(frozen, tmp_path / "r.json", final=True, tree_clean=True)
    assert len(problems) == 1 and "SHA-256" in problems[0]
    model_file.unlink()
    problems = et.lock_problems(frozen, tmp_path / "r.json", final=True, tree_clean=True)
    assert len(problems) == 1 and "absent" in problems[0]


def test_main_refuses_without_mode_and_bad_paths(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="exactement un mode"):
        et.main([])
    with pytest.raises(SystemExit, match="exactement un mode"):
        et.main(["--final-test", "--repetition-val"])
    with pytest.raises(SystemExit, match="chemins sont fixes"):
        et.main(["--final-test", "--out-dir", str(tmp_path)])
    monkeypatch.chdir(tmp_path)                       # répétition interdite dans le dossier courant
    with pytest.raises(SystemExit, match="hors du dépôt"):
        et.main(["--repetition-val", "--frozen", "g.json", "--out-dir", str(tmp_path / "sortie")])


def test_main_refuses_before_loading_when_results_exist(tmp_path, monkeypatch):
    frozen, _ = make_frozen(tmp_path)
    frozen_path = tmp_path / "gel.json"
    frozen_path.write_text(json.dumps(frozen))
    out = tmp_path / "sortie"
    out.mkdir()
    (out / et.RESULTS_NAME).write_text("{}")
    monkeypatch.setattr(et, "score_split", lambda *a: pytest.fail("le jeu ne doit pas être chargé"))
    (tmp_path / "depot").mkdir()
    monkeypatch.chdir(tmp_path / "depot")             # dossier courant ≠ dossier de sortie
    with pytest.raises(SystemExit, match="existe déjà"):
        et.main(["--repetition-val", "--frozen", str(frozen_path), "--out-dir", str(out)])


def test_check_rules():
    ok_crit = {"precision": 0.91, "alertes": 60}
    ok_susp = {"alertes_par_jour": 240.0}
    assert fr.check_rules(ok_crit, ok_susp) == []
    assert len(fr.check_rules({"precision": 0.89, "alertes": 40}, {"alertes_par_jour": 251.0})) == 3


def test_expected_precision():
    # taux 1 %, rappel 0,5, taux de faux positifs 0,001 : 0,005 / (0,005 + 0,00099)
    assert et.expected_precision(0.5, 0.001, 0.01) == pytest.approx(0.005 / (0.005 + 0.99 * 0.001))
    # plus de fraude -> précision attendue plus haute, à rappel et faux positifs égaux
    assert et.expected_precision(0.5, 0.001, 0.05) > et.expected_precision(0.5, 0.001, 0.01)
    assert np.isnan(et.expected_precision(0.0, 0.0, 0.01))


def test_recall_at_precision():
    y = np.array([1, 1, 0, 1, 0, 0])
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.2, 0.1])
    assert et.recall_at_precision(y, s, 0.9) == pytest.approx(2 / 3)    # 2 premières : précision 1
    assert et.recall_at_precision(y, s, 0.7) == pytest.approx(1.0)      # 4 premières : 3/4
