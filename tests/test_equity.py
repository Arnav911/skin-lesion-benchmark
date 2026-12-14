from __future__ import annotations

import numpy as np

from skinbench.evaluate.metrics import fast_auroc
from skinbench.stats.equity import boot_p, cluster_members, resample, stratum_metrics
from sklearn.metrics import roc_auc_score


def test_fast_auroc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    s = np.round(rng.normal(size=300) + y, 1)
    assert abs(fast_auroc(y, s) - roc_auc_score(y, s)) < 1e-12
    assert np.isnan(fast_auroc(np.zeros(5), np.arange(5)))


def test_stratum_metrics_suppressed_when_too_few_cases():
    y = np.array([1] * 5 + [0] * 50)
    m = stratum_metrics(y, np.linspace(0, 1, 55), np.ones(55))
    assert np.isnan(m["auroc"]) and np.isnan(m["sensitivity"]) and np.isfinite(m["ece"])


def test_stratum_metrics_locked_threshold_rates():
    y = np.array([1] * 20 + [0] * 20)
    pred = np.array([1] * 15 + [0] * 5 + [1] * 4 + [0] * 16)
    m = stratum_metrics(y, np.where(pred == 1, 0.9, 0.1), pred)
    assert m["sensitivity"] == 0.75 and m["specificity"] == 0.8


def test_resample_keeps_groups_whole_and_strata_sizes():
    groups = np.repeat(np.arange(30), 2)
    strata = np.where(groups < 10, "V-VI", "I-II")
    members = cluster_members(groups, strata)
    idx = resample(members, np.random.default_rng(1))
    assert len(idx) == len(groups)
    assert (strata[idx] == "V-VI").sum() == 20  # stratum size fixed
    counts = np.bincount(groups[idx], minlength=30)
    assert (counts % 2 == 0).all()  # whole groups only


def test_boot_p():
    assert boot_p(np.ones(999)) == 2 / 1000
    assert boot_p(np.r_[-np.ones(500), np.ones(500)]) == 1.0


def test_in_scope_malignant():
    from skinbench.stats.equity import in_scope_malignant
    for d in ["melanoma-in-situ", "basal-cell-carcinoma-nodular", "squamous cell carcinoma", "lentigo maligna",
              "superficial spreading melanoma ssm", "squamous-cell-carcinoma-keratoacanthoma", "BCC", "mel"]:
        assert in_scope_malignant(d), d
    for d in ["mycosis-fungoides", "kaposi sarcoma", "metastatic-carcinoma", "leukemia-cutis", "malignant",
              "sebaceous-carcinoma"]:
        assert not in_scope_malignant(d), d
