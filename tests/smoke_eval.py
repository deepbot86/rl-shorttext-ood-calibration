"""End-to-end smoke for the eval harness: base model -> scores -> metrics -> results.json.

Uses BASE models on a 50-example CLINC150 subset. NOTE: quality numbers are
meaningless for a base (un-SFT'd) model -> this validates the PIPELINE, not a
result. Outputs go to runs_smoke/ and are deleted afterwards so they can never be
mistaken for a real experiment result.

  CUDA_VISIBLE_DEVICES=0 python tests/smoke_eval.py
"""

import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from calib.config import load_config
from calib.eval import run_eval

CACHE = "/home/ec2-user/SageMaker/maestro_eval/cache_dir"
SMOKE_ROOT = "runs_smoke"


def _check(res, family_label):
    assert "baselines" in res and res["baselines"], "no baselines block"
    for sk, blk in res["baselines"].items():
        for regime in ("near", "far"):
            if blk.get(regime) is None:
                continue
            a = blk[regime]["auroc"]
            assert (a != a) or (0.0 <= a <= 1.0), f"{sk}/{regime} AUROC out of range: {a}"
    cal = res["calibration"]
    for key in ("ece", "brier", "nll", "inf_ece"):
        assert key in cal
    assert 0.0 <= res["quality"]["accuracy"] <= 1.0
    assert res["ood_primary_score"] in res["baselines"]
    print(f"  [OK] {family_label}: primary={res['ood_primary_score']} "
          f"near-AUROC={res['ood'].get('auroc'):.3f} "
          f"ece={cal['ece']:.3f} inf_ece={cal['inf_ece']:.3f} "
          f"acc={res['quality']['accuracy']:.3f} "
          f"baselines={list(res['baselines'])} | {res['eval_seconds']}s")


def run_one(model_id, method, family_label, mc_passes):
    cfg = load_config(overrides={
        "model": model_id, "dataset": "clinc150", "method": method, "ft_regime": "full",
        "seed": 0, "smoke": True, "smoke_size": 50, "output_root": SMOKE_ROOT, "cache_dir": CACHE,
        "max_target_len": 8,
    })
    res = run_eval(cfg, checkpoint=None, mc_passes=mc_passes, write=True)
    rp = os.path.join(SMOKE_ROOT, cfg.exp_id, "results.json")
    assert os.path.exists(rp), f"results.json not written: {rp}"
    json.loads(open(rp).read())  # parses
    _check(res, family_label)


if __name__ == "__main__":
    print("=== eval harness end-to-end smoke (base models; pipeline only) ===")
    run_one("facebook/bart-base", "mahalanobis_static", "bart/enc-dec + MC-dropout", mc_passes=3)
    run_one("gpt2", "msp", "gpt2/decoder-only", mc_passes=0)
    # wrapper (tau-scaled) generation path
    run_one("facebook/bart-base", "entropy_rl", "bart wrapper (tau generate)", mc_passes=0)
    shutil.rmtree(SMOKE_ROOT, ignore_errors=True)
    print("cleaned up runs_smoke/")
    print("\nEVAL HARNESS SMOKE PASSED")
