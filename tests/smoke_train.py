"""Vertical-slice smoke: SFT -> entropy-RL -> eval, both families, 50 examples, GPU 0.

Validates the training path end to end and that a real (non-base) results.json is
produced from an RL checkpoint. Quality on 50 examples / few steps is not a result;
this checks correctness. Smoke dirs are deleted afterwards.

  CUDA_VISIBLE_DEVICES=0 python tests/smoke_train.py
"""

import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from calib.config import load_config
from calib.data import load_bundle
from calib.train import run_sft, sft_checkpoint_path
from calib.rl import run_entropy_rl
from calib.eval import run_eval

CACHE = "/home/ec2-user/SageMaker/maestro_eval/cache_dir"
SFT_ROOT = "sft_cache_smoke"
RUN_ROOT = "runs_smoke_train"


def ok(m):
    print(f"  [OK] {m}")


def slice_for(model_id, label):
    print(f"\n=== {label} ({model_id}) ===")
    base = dict(model=model_id, dataset="clinc150", ft_regime="full", seed=0,
                smoke=True, smoke_size=50, smoke_rl_steps=4, cache_dir=CACHE,
                sft_cache_root=SFT_ROOT, output_root=RUN_ROOT, max_target_len=8)
    base["train.batch_size"] = 16
    base["train.mini_batch_size"] = 8
    bundle = load_bundle("clinc150", CACHE, seed=0, smoke=True, smoke_size=50)

    # 1) SFT (cached)
    cfg = load_config(overrides={**base, "method": "msp"})
    sft_path = run_sft(cfg, bundle=bundle)
    assert os.path.exists(os.path.join(sft_path, "sft_meta.json"))
    res_sft = run_eval(cfg, checkpoint=sft_path, bundle=bundle, write=False)
    ok(f"SFT done -> {sft_path}; SFT-model acc={res_sft['quality']['accuracy']:.3f}")

    # 2) cache hit on second call
    sft_path2 = run_sft(cfg, bundle=bundle)
    assert sft_path2 == sft_path
    ok("SFT cache hit (idempotent)")

    # 3) entropy-RL
    rl_cfg = load_config(overrides={**base, "method": "entropy_rl"})
    rl_path = run_entropy_rl(rl_cfg, sft_path, bundle=bundle)
    assert os.path.exists(os.path.join(rl_path, "temperature_head.pt")), "temp head not saved"
    assert os.path.exists(os.path.join(rl_path, "rl_meta.json"))
    ok(f"entropy-RL done -> {rl_path}")

    # 4) eval the RL model -> real results.json
    res = run_eval(rl_cfg, checkpoint=rl_path, bundle=bundle, write=True)
    rp = os.path.join(RUN_ROOT, rl_cfg.exp_id, "results.json")
    assert os.path.exists(rp)
    d = res["diagnostics"]
    assert "entropy_gap" in d and res["ood_primary_score"] == "entropy"
    ok(f"RL eval: near-AUROC(entropy)={res['ood'].get('auroc'):.3f} "
       f"H_id={d['id_entropy_mean']:.3f} H_ood={d['ood_entropy_mean']:.3f} "
       f"gap={d['entropy_gap']:.3f} acc={res['quality']['accuracy']:.3f}")


if __name__ == "__main__":
    try:
        slice_for("facebook/bart-base", "encoder-decoder")
        slice_for("gpt2", "decoder-only")
        print("\nTRAIN VERTICAL-SLICE SMOKE PASSED")
    finally:
        shutil.rmtree(SFT_ROOT, ignore_errors=True)
        shutil.rmtree(RUN_ROOT, ignore_errors=True)
        print("cleaned up smoke dirs")
