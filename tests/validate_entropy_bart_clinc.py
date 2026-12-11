"""Single real validation config: does entropy-RL move the gap the right way?

BART-base, CLINC150, full FT, seed 0:
  * 3-epoch SFT on the full ID train (cached, real checkpoint)
  * full entropy-RL (id_sample_size=1000) for rl_epochs
  * eval on capped test splits -> real results.json under runs/

Success criteria we print (not asserted; honest reporting):
  * entropy gap (H_ood - H_id) should be POSITIVE after RL (and larger than SFT's)
  * entropy-AUROC (near-OOD) should beat MSP/energy from the same eval
This is one seed / one config -> a validation, not a paper number.

  CUDA_VISIBLE_DEVICES=<g> python tests/validate_entropy_bart_clinc.py
"""

import json
import logging
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(level=logging.INFO, format="%(message)s")
logging.getLogger("calib.rl.entropy_trainer").setLevel(logging.INFO)

from calib.config import load_config
from calib.data import load_bundle
from calib.train import run_sft
from calib.rl import run_entropy_rl
from calib.eval import run_eval

CACHE = os.environ.get("CALIB_CACHE_DIR", "cache_dir")


def main():
    t0 = time.time()
    overrides = {
        "model": "facebook/bart-base", "dataset": "clinc150", "method": "entropy_rl",
        "ft_regime": "full", "seed": 0, "cache_dir": CACHE,
        "output_root": "runs_validate", "sft_cache_root": "sft_cache",
        "max_input_len": 64, "max_target_len": 12, "id_sample_size": 1000,
        "train.sft_epochs": 3, "train.sft_batch_size": 32, "train.sft_lr": 5e-5,
        # --- self-critical (stable default): advantage = R(sample)-R(greedy) + KL penalty ---
        "train.rl_algo": "self_critical",
        "train.batch_size": 32, "train.rl_epochs": 4, "train.lr": 1e-5,
        "train.backbone_lr_scale": 0.1, "train.warmup_head_steps": 20,
        "train.init_kl_coef": 0.2,
        # reward tune: keep ID correct + low-entropy, push OOD entropy harder
        "entropy.lambda_q": 0.5, "entropy.lambda_c": 1.0, "entropy.lambda_e": 1.0,
        "entropy.h0": 2.0,
    }
    cfg = load_config(overrides=overrides)
    print(f"[validate] config: {cfg.exp_id}")
    bundle = load_bundle("clinc150", CACHE, seed=0, smoke=False, max_test=600)
    print(f"[validate] bundle: {bundle.summary()}")

    # 1) SFT (cached, full ID train)
    print("[validate] SFT (3 epochs, full ID train)...", flush=True)
    sft_path = run_sft(cfg, bundle=bundle)

    # 1b) eval the SFT model (baselines + pre-RL entropy gap)
    sft_cfg = load_config(overrides={**overrides, "method": "msp"})
    res_sft = run_eval(sft_cfg, checkpoint=sft_path, bundle=bundle, md_fit_size=2000, write=False)
    print(f"[validate] SFT eval: acc={res_sft['quality']['accuracy']:.3f} "
          f"macroF1={res_sft['quality']['macro_f1']:.3f} "
          f"entropy_gap={res_sft['diagnostics']['entropy_gap']:.3f} "
          f"entropy-AUROC(near)={res_sft['baselines']['entropy']['near']['auroc']:.3f}", flush=True)

    # 2) entropy-RL (full)
    print("[validate] entropy-RL...", flush=True)
    rl_path = run_entropy_rl(cfg, sft_path, bundle=bundle)

    # 3) eval the RL model -> real results.json
    print("[validate] RL eval...", flush=True)
    res = run_eval(cfg, checkpoint=rl_path, bundle=bundle, md_fit_size=2000, write=True)

    d = res["diagnostics"]
    bl = res["baselines"]
    print("\n================ VALIDATION RESULTS (BART / CLINC150 / seed 0) ================")
    print(f"  ID quality:        acc={res['quality']['accuracy']:.3f}  macroF1={res['quality']['macro_f1']:.3f}")
    print(f"  entropy gap:       SFT={res_sft['diagnostics']['entropy_gap']:+.3f}  ->  RL={d['entropy_gap']:+.3f}   (want POSITIVE & larger)")
    print(f"  H_id / H_ood (RL): {d['id_entropy_mean']:.3f} / {d['ood_entropy_mean']:.3f}")
    print("  near-OOD AUROC by score:")
    for k in ["entropy", "msp_ood", "energy", "mahalanobis"]:
        if k in bl and bl[k].get("near"):
            print(f"     {k:12s} {bl[k]['near']['auroc']:.3f}   (far={bl[k]['far']['auroc']:.3f} fpr95={bl[k]['near']['fpr95']:.3f})")
    print(f"  calibration: ECE={res['calibration']['ece']:.3f} inf_ECE={res['calibration']['inf_ece']:.3f} "
          f"(temp-scaled ECE={res['calibration'].get('ece_temp_scaled', float('nan')):.3f})")
    print(f"  selective:   AURC={res['selective']['aurc']:.3f}")
    print(f"  total wall-clock: {(time.time()-t0)/60:.1f} min")
    print(f"  results.json -> {cfg.output_root}/{cfg.exp_id}/results.json")


if __name__ == "__main__":
    main()
