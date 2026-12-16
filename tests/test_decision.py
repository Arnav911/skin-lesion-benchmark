import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from skinbench.evaluate.decision import net_benefit, oracle_sensitivity, rates, treat_all, unit_counts  # noqa: E402
from skinbench.evaluate.metrics import at_threshold  # noqa: E402


def test_unit_counts_match_image_level_rates():
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 2, 300), rng.random(300)
    units = rng.integers(0, 40, 300)
    c = unit_counts(units, y, p >= 0.4, 40)
    r = rates(c.sum(0))
    ref = at_threshold(y, p, 0.4)
    assert np.isclose(r["sensitivity"], ref["sensitivity"]) and np.isclose(r["specificity"], ref["specificity"])
    assert c.sum() == 300


def test_oracle_sensitivity_meets_target():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    p = np.clip(y * 0.3 + rng.random(500) * 0.7, 0, 1)
    sens, thr = oracle_sensitivity(y, p, 0.8)
    r = at_threshold(y, p, thr)
    assert r["specificity"] >= 0.8 and np.isclose(r["sensitivity"], sens)


def test_net_benefit_perfect_and_treat_all():
    y = np.array([1, 1, 0, 0, 0])
    n = len(y)
    assert np.isclose(net_benefit(2, 0, n, 0.2), 0.4)                      # perfect: NB = prevalence
    assert np.isclose(net_benefit(2, 3, n, 0.2), treat_all(0.4, 0.2))       # everyone positive = treat all
    assert np.isclose(treat_all(0.4, 0.2), 0.4 - 0.6 * 0.25)
