"""DARL vertical-slice smoke: SFT -> distance-RL -> eval (d_min primary), 50 ex, GPU 0.

Validates the GMM, dual anchor/target + EMA + resync, the distance reward loop, the
saved dual_gmm.pkl, and eval scoring d_min. Numbers are not results (untrained, 4 steps).

  CUDA_VISIBLE_DEVICES=0 python tests/smoke_darl.py
"""

import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from calib.config import load_config
from calib.data import load_bundle
from calib.train import run_sft
from calib.rl import run_distance_rl
from calib.eval import run_eval

CACHE = "/home/ec2-user/SageMaker/maestro_eval/cache_dir"
SFT_ROOT = "sft_cache_smoke"
RUN_ROOT = "runs_smoke_darl"


def ok(m):
    print(f"  [OK] {m}")


def slice_for(model_id, label, combined):
    method = "combined" if combined else "distance_rl"
    print(f"\n=== {label} ({model_id}, {method}) ===")
    base = dict(model=model_id, dataset="clinc150", ft_regime="full", seed=0,
                smoke=True, smoke_size=50, smoke_rl_steps=4, cache_dir=CACHE,
                sft_cache_root=SFT_ROOT, output_root=RUN_ROOT, max_target_len=8)
    base["train.batch_size"] = 16
    base["train.rl_algo"] = "self_critical"
    base["distance.n_components"] = 4
    bundle = load_bundle("clinc150", CACHE, seed=0, smoke=True, smoke_size=50)

    sft_cfg = load_config(overrides={**base, "method": "msp"})
    sft_path = run_sft(sft_cfg, bundle=bundle)
    ok(f"SFT ready -> {sft_path}")

    cfg = load_config(overrides={**base, "method": method})
    rl_path = run_distance_rl(cfg, sft_path, bundle=bundle, combined=combined, anchor_fit_size=200)
    assert os.path.exists(os.path.join(rl_path, "dual_gmm.pkl")), "dual GMM not saved"
    ok(f"{method}-RL done -> {rl_path} (dual_gmm.pkl saved)")

    res = run_eval(cfg, checkpoint=rl_path, bundle=bundle, md_fit_size=200, write=True)
    assert "darl_dmin" in res["baselines"], "darl_dmin not scored in eval"
    assert res["ood_primary_score"] == "darl_dmin", res["ood_primary_score"]
    near = res["baselines"]["darl_dmin"]["near"]["auroc"]
    ok(f"eval: primary=darl_dmin near-AUROC={near:.3f} "
       f"(mahalanobis={res['baselines']['mahalanobis']['near']['auroc']:.3f}) "
       f"acc={res['quality']['accuracy']:.3f}")


if __name__ == "__main__":
    try:
        slice_for("facebook/bart-base", "encoder-decoder", combined=False)
        slice_for("gpt2", "decoder-only", combined=False)
        slice_for("facebook/bart-base", "encoder-decoder", combined=True)
        print("\nDARL SMOKE PASSED")
    finally:
        shutil.rmtree(SFT_ROOT, ignore_errors=True)
        shutil.rmtree(RUN_ROOT, ignore_errors=True)
        print("cleaned up smoke dirs")
