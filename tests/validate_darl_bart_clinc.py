"""Real DARL validation: distance_rl on BART/CLINC150 (SFT cached). Confirms the
learned d_min is informative (target: competitive with static Mahalanobis 0.967) and
that d_min correlates with perplexity (paper's rho~0.7 claim, directionally)."""

import logging
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
logging.basicConfig(level=logging.INFO, format="%(message)s")

from calib.config import load_config
from calib.data import load_bundle
from calib.train import run_sft
from calib.rl import run_distance_rl
from calib.eval import run_eval

CACHE = os.environ.get("CALIB_CACHE_DIR", "cache_dir")


def main():
    t0 = time.time()
    ov = {
        "model": "facebook/bart-base", "dataset": "clinc150", "method": "distance_rl",
        "ft_regime": "full", "seed": 0, "cache_dir": CACHE,
        "output_root": "runs_validate", "sft_cache_root": "sft_cache",
        "max_input_len": 64, "max_target_len": 12, "id_sample_size": 1000,
        "train.sft_epochs": 3, "train.sft_batch_size": 32, "train.sft_lr": 5e-5,
        "train.rl_algo": "self_critical", "train.batch_size": 32, "train.rl_epochs": 4,
        "train.lr": 1e-5, "train.backbone_lr_scale": 0.1, "train.warmup_head_steps": 20,
        "train.init_kl_coef": 0.2,
        "distance.n_components": 8, "distance.lambda_d": 0.5, "distance.lambda_repel": 1.0,
        "distance.margin": 3.0, "distance.k_sync": 2,
    }
    cfg = load_config(overrides=ov)
    bundle = load_bundle("clinc150", CACHE, seed=0, smoke=False, max_test=600)
    print(f"[darl] {cfg.exp_id} | bundle {bundle.summary()}")
    sft_path = run_sft(cfg, bundle=bundle)
    print("[darl] distance-RL...", flush=True)
    rl_path = run_distance_rl(cfg, sft_path, bundle=bundle, anchor_fit_size=2000)
    print("[darl] eval...", flush=True)
    res = run_eval(cfg, checkpoint=rl_path, bundle=bundle, md_fit_size=2000, write=True)
    bl = res["baselines"]
    print("\n========== DARL VALIDATION (BART / CLINC150 / seed 0) ==========")
    print(f"  ID accuracy: {res['quality']['accuracy']:.3f}")
    print("  near-OOD AUROC by score:")
    for k in ["darl_dmin", "mahalanobis", "entropy", "msp_ood", "energy"]:
        if k in bl and bl[k].get("near"):
            print(f"     {k:12s} near={bl[k]['near']['auroc']:.3f} far={bl[k]['far']['auroc']:.3f} "
                  f"fpr95={bl[k]['near']['fpr95']:.3f}")
    print(f"  d_min <-> perplexity Spearman: {res['diagnostics']['spearman_dmin_ppl']}")
    print(f"  calibration ECE={res['calibration']['ece']:.3f}  AURC={res['selective']['aurc']:.3f}")
    print(f"  wall-clock: {(time.time()-t0)/60:.1f} min -> {cfg.output_root}/{cfg.exp_id}/results.json")


if __name__ == "__main__":
    main()
