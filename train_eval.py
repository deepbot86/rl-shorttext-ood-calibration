#!/usr/bin/env python
"""train_eval.py — one (model x dataset x method x ft x seed) run, pinned to one GPU.

Reads a tier YAML (base config + eval knobs), merges the axis values, then:
  SFT (cached/shared) -> [RL for entropy_rl/distance_rl/combined | none for baselines]
  -> eval -> results.json  (idempotent: skips if results.json already complete)

Invoked by run_sweep.py as:
  CUDA_VISIBLE_DEVICES=<g> python train_eval.py --tier configs/tier1.yaml \
      --model M --dataset D --method ME --ft-regime full --seed S [--rl-algo A] [--smoke]
"""

import argparse
import logging
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import yaml

from calib.config import config_for_run, is_run_complete, set_global_seed
from calib.data import load_bundle
from calib.eval import run_eval
from calib.rl import run_distance_rl, run_entropy_rl
from calib.train import run_sft

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("train_eval")

def build_cfg(tier: dict, args):
    from run_sweep import variant_overrides
    variant = getattr(args, "variant", None) or ""
    extra = {"variant": variant} if variant else {}
    return config_for_run(tier.get("base"), model=args.model, dataset=args.dataset,
                          method=args.method, ft_regime=args.ft_regime, seed=args.seed,
                          rl_algo=args.rl_algo, smoke=args.smoke,
                          overrides=variant_overrides(tier, variant), **extra)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--ft-regime", dest="ft_regime", default="full")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rl-algo", dest="rl_algo", default=None,
                    help="entropy_rl estimator; overrides base.train.rl_algo of the tier")
    ap.add_argument("--variant", default=None, help="name of a tier `variants` entry")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--output-root", dest="output_root", default=None)
    args = ap.parse_args()

    with open(args.tier) as f:
        tier = yaml.safe_load(f)
    ev = tier.get("eval", {})
    if args.output_root:
        tier.setdefault("base", {})["output_root"] = args.output_root
    cfg = build_cfg(tier, args)
    set_global_seed(cfg.seed)

    if is_run_complete(cfg):
        logger.info("SKIP (already complete): %s", cfg.exp_id)
        return 0

    logger.info("RUN %s", cfg.exp_id)
    bundle = load_bundle(cfg.dataset, cfg.cache_dir, seed=cfg.seed,
                         smoke=cfg.smoke, smoke_size=cfg.smoke_size,
                         max_test=None if cfg.smoke else ev.get("max_test"),
                         holdout_val=cfg.holdout_val, val_size=cfg.val_size)

    sft_path = run_sft(cfg, bundle=bundle)

    if cfg.method == "entropy_rl":
        ckpt = run_entropy_rl(cfg, sft_path, bundle=bundle)
    elif cfg.method == "distance_rl":
        ckpt = run_distance_rl(cfg, sft_path, bundle=bundle, combined=False)
    elif cfg.method == "combined":
        ckpt = run_distance_rl(cfg, sft_path, bundle=bundle, combined=True)
    else:  # baselines: evaluate the shared SFT model
        ckpt = sft_path

    mc = ev.get("mc_passes", 0) if cfg.method == "baselines" else 0
    run_eval(cfg, checkpoint=ckpt, bundle=bundle,
             md_fit_size=ev.get("md_fit_size"), mc_passes=mc, write=True)
    logger.info("DONE %s", cfg.exp_id)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
