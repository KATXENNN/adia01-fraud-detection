"""Tests du PSI (ml/src/feature_checks.py) : pas besoin de Spark."""
import numpy as np

from ml.src.feature_checks import psi


def test_psi_identical_is_zero():
    rng = np.random.default_rng(0)
    x = np.where(rng.random(20000) < 0.7, 0.0, rng.lognormal(5, 1, 20000))
    assert abs(psi(x, x)) < 1e-12


def test_psi_detects_more_zeros():
    """Même distribution des valeurs non nulles, mais beaucoup plus de zéros : la classe des zéros
    doit faire monter le PSI (sinon les déciles fusionnés le cacheraient)."""
    rng = np.random.default_rng(1)
    ref = np.where(rng.random(50000) < 0.5, 0.0, rng.lognormal(5, 1, 50000))
    cur = np.where(rng.random(50000) < 0.9, 0.0, rng.lognormal(5, 1, 50000))
    assert psi(ref, cur) > 0.25


def test_psi_none_when_too_few_nonzero():
    ref = np.zeros(100000)
    ref[:500] = 1.0                       # 0,5 % de valeurs non nulles
    assert psi(ref, ref) is None
