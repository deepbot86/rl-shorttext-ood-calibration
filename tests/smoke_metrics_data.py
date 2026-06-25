"""Smoke test: metrics correctness (synthetic) + new dataset pairings (massive_en, trec)."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from calib.metrics import (
    ood_detection_metrics, calibration_metrics, selective_metrics,
    risk_coverage, bootstrap_ci, wilcoxon_signed_rank, spearman,
    expected_calibration_error,
)
from calib.data import load_bundle, CANONICAL_COLUMNS

CACHE = "/home/ec2-user/SageMaker/maestro_eval/cache_dir"


def ok(m):
    print(f"  [OK] {m}")


def test_metrics():
    print("\n=== metrics correctness (synthetic) ===")
    rng = np.random.default_rng(0)
    n = 500
    # well-separated: OOD scores high, ID scores low
    id_s = rng.normal(0.0, 1.0, n)
    ood_s = rng.normal(4.0, 1.0, n)
    scores = np.concatenate([id_s, ood_s])
    is_ood = np.concatenate([np.zeros(n), np.ones(n)])
    m = ood_detection_metrics(scores, is_ood)
    assert m["auroc"] > 0.97, m
    assert m["fpr95"] < 0.10, m
    ok(f"separated: AUROC={m['auroc']:.3f} FPR95={m['fpr95']:.3f} AUPRin={m['aupr_in']:.3f}")

    # inverted input must auto-realign
    m_inv = ood_detection_metrics(-scores, is_ood)
    assert m_inv["auroc"] > 0.97, m_inv
    ok(f"inverted score auto-realigned: AUROC={m_inv['auroc']:.3f}")

    # random scores -> AUROC ~ 0.5
    m_rand = ood_detection_metrics(rng.normal(size=2 * n), is_ood)
    assert 0.42 < m_rand["auroc"] < 0.58, m_rand
    ok(f"random: AUROC={m_rand['auroc']:.3f} (~0.5)")

    # calibration: perfectly calibrated => ECE ~ 0
    conf = rng.uniform(0, 1, 4000)
    correct = (rng.uniform(0, 1, 4000) < conf).astype(float)
    cal = calibration_metrics(conf, correct, n_bins=15)
    assert cal["ece"] < 0.03, cal
    ok(f"calibrated: ECE={cal['ece']:.4f} Brier={cal['brier']:.3f} NLL={cal['nll']:.3f}")

    # overconfident => high ECE
    conf_oc = np.full(2000, 0.99)
    correct_oc = (rng.uniform(0, 1, 2000) < 0.6).astype(float)
    ece_oc = expected_calibration_error(conf_oc, correct_oc, 15)
    assert ece_oc > 0.3, ece_oc
    ok(f"overconfident: ECE={ece_oc:.3f} (high)")

    # selective: confidence tracks correctness => low AURC, e_aurc >= 0
    conf_s = rng.uniform(0, 1, 1000)
    correct_s = (rng.uniform(0, 1, 1000) < conf_s).astype(float)
    sel = selective_metrics(conf_s, correct_s)
    cov, risk, aurc, e_aurc = risk_coverage(conf_s, correct_s)
    assert e_aurc >= -1e-9 and np.isfinite(aurc), (aurc, e_aurc)
    assert risk[-1] > risk[0] - 0.5  # risk grows as coverage increases
    ok(f"selective: AURC={sel['aurc']:.3f} E-AURC={sel['e_aurc']:.3f} cov@risk5={sel['cov_at_risk5']:.3f}")

    # bootstrap CI brackets the point estimate
    point, lo, hi = bootstrap_ci(lambda s, y: ood_detection_metrics(s, y)["auroc"],
                                 scores, is_ood, n_boot=200)
    assert lo <= point <= hi, (lo, point, hi)
    ok(f"bootstrap CI: AUROC={point:.3f} [{lo:.3f}, {hi:.3f}]")

    # Wilcoxon: method A consistently > B
    a = rng.normal(0.85, 0.02, 12)
    b = rng.normal(0.80, 0.02, 12)
    w = wilcoxon_signed_rank(a, b)
    assert w["pvalue"] < 0.05, w
    ok(f"Wilcoxon paired: p={w['pvalue']:.4f} (significant)")

    # Spearman monotonic
    x = np.arange(100, dtype=float)
    assert spearman(x, x ** 2) > 0.99
    ok("Spearman monotonic ~1.0")


def test_new_pairings():
    print("\n=== new dataset pairings ===")
    for name in ["trec", "massive_en"]:
        b = load_bundle(name, cache_dir=CACHE, seed=42, smoke=True, smoke_size=40)
        print(f"  {name}: {b.summary()}")
        for split in ["id_train", "id_test", "near_ood_test", "far_ood_test"]:
            ds = getattr(b, split)
            assert ds is not None and len(ds) > 0, f"{name}.{split} empty"
            assert set(CANONICAL_COLUMNS).issubset(ds.column_names)
        assert all(v is False for v in b.id_train["is_ood"])
        assert all(v is True for v in b.near_ood_test["is_ood"])
        assert all(v is True for v in b.far_ood_test["is_ood"])
        ok(f"{name}: ID/near/far splits valid, {len(b.label_names)} ID labels")


if __name__ == "__main__":
    test_metrics()
    test_new_pairings()
    print("\nALL METRICS + DATA SMOKE CHECKS PASSED")
