#!/usr/bin/env python
"""run_sweep.py — embarrassingly-parallel sweep over GPUs (one job per GPU).

Expands a tier YAML's axes into run specs, skips any with a complete results.json
(idempotent / resumable), and keeps up to N_GPUS subprocesses in flight, each pinned
to one GPU via CUDA_VISIBLE_DEVICES. Per-run logs go to runs/<exp_id>/train.log; a
failed run gets a FAILED marker (stderr tail) and does NOT crash the queue.

  python run_sweep.py --tier configs/tier1.yaml                 # full tier
  python run_sweep.py --tier configs/tier1.yaml --max-runs 2    # dry-run (first 2)
  python run_sweep.py --tier configs/tier1.yaml --gpus 0,1,2,3  # subset of GPUs
  python run_sweep.py --tier configs/tier1.yaml --smoke         # 50-ex smoke per run
"""

import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calib.config import config_from_dict

HERE = os.path.dirname(os.path.abspath(__file__))
PYEXE = sys.executable


def expand_specs(tier: dict):
    a = tier["axes"]
    specs = []
    for model, dataset, method, ft, seed in itertools.product(
        a["models"], a["datasets"], a["methods"], a["ft_regimes"], a["seeds"]
    ):
        specs.append({"model": model, "dataset": dataset, "method": method,
                      "ft_regime": ft, "seed": seed})
    return specs


def spec_cfg(tier: dict, spec: dict):
    d = dict(tier.get("base", {}))
    d.update(**spec)
    return config_from_dict(d)


def env_for(gpu: int):
    e = dict(os.environ)
    e["CUDA_VISIBLE_DEVICES"] = str(gpu)
    e["WANDB_DISABLED"] = "true"
    e["WANDB_MODE"] = "offline"
    e["TOKENIZERS_PARALLELISM"] = "false"
    e["HF_HUB_DISABLE_TELEMETRY"] = "1"
    # everything is pre-cached; force offline so 8 concurrent jobs don't hammer the
    # HF Hub API (revision checks) and trip a 429 rate-limit.
    e["HF_HUB_OFFLINE"] = "1"
    e["HF_DATASETS_OFFLINE"] = "1"
    e["TRANSFORMERS_OFFLINE"] = "1"
    e["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    cache = "/home/ec2-user/SageMaker/maestro_eval/cache_dir"
    e.setdefault("HF_HOME", cache)
    e.setdefault("HF_DATASETS_CACHE", cache)
    return e


def launch(tier_path: str, spec: dict, gpu: int, run_dir: Path, smoke: bool, out_root: str = None):
    run_dir.mkdir(parents=True, exist_ok=True)
    log = open(run_dir / "train.log", "w")
    cmd = [PYEXE, os.path.join(HERE, "train_eval.py"), "--tier", tier_path,
           "--model", spec["model"], "--dataset", spec["dataset"],
           "--method", spec["method"], "--ft-regime", spec["ft_regime"],
           "--seed", str(spec["seed"])]
    if smoke:
        cmd.append("--smoke")
    if out_root:
        cmd += ["--output-root", out_root]
    proc = subprocess.Popen(cmd, env=env_for(gpu), stdout=log, stderr=subprocess.STDOUT)
    return proc, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", required=True)
    ap.add_argument("--gpus", default=None, help="comma-separated GPU ids; default all 8")
    ap.add_argument("--max-runs", type=int, default=None, help="dry-run: cap number of runs")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--output-root", dest="output_root", default=None)
    ap.add_argument("--poll", type=float, default=3.0)
    args = ap.parse_args()

    tier = yaml.safe_load(open(args.tier).read())
    if args.output_root:
        tier.setdefault("base", {})["output_root"] = args.output_root
    gpus = [int(g) for g in args.gpus.split(",")] if args.gpus else list(range(8))
    specs = expand_specs(tier)

    # idempotent filter
    todo = []
    done0 = 0
    for spec in specs:
        cfg = spec_cfg(tier, spec)
        rp = Path(cfg.output_root) / cfg.exp_id / "results.json"
        if rp.exists():
            try:
                json.loads(rp.read_text())
                done0 += 1
                continue
            except Exception:
                pass
        todo.append((spec, cfg.exp_id, Path(cfg.output_root) / cfg.exp_id))
    if args.max_runs is not None:
        todo = todo[: args.max_runs]

    print(f"sweep: {len(specs)} total | {done0} already complete | {len(todo)} to run "
          f"| {len(gpus)} GPUs {gpus}{' | SMOKE' if args.smoke else ''}")
    state_path = Path(tier.get("base", {}).get("output_root", "runs")) / "sweep_state.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)

    free = list(gpus)
    running = {}   # gpu -> (proc, log, exp_id, spec, t0)
    pending = list(todo)
    results = {"done": [], "failed": []}
    t_start = time.time()

    def write_state():
        state_path.write_text(json.dumps({
            "total": len(specs), "precomplete": done0, "to_run": len(todo),
            "running": {g: r[2] for g, r in running.items()},
            "done": results["done"], "failed": results["failed"],
            "pending": len(pending), "elapsed_min": round((time.time() - t_start) / 60, 1),
        }, indent=2))

    while pending or running:
        while free and pending:
            gpu = free.pop(0)
            spec, exp_id, run_dir = pending.pop(0)
            proc, log = launch(args.tier, spec, gpu, run_dir, args.smoke, args.output_root)
            running[gpu] = (proc, log, exp_id, spec, time.time())
            print(f"[gpu{gpu}] launch {exp_id}")
        for gpu, (proc, log, exp_id, spec, t0) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            log.close()
            run_dir = Path(spec_cfg(tier, spec).output_root) / exp_id
            ok = (run_dir / "results.json").exists() and rc == 0
            dt = round((time.time() - t0) / 60, 1)
            if ok:
                results["done"].append(exp_id)
                print(f"[gpu{gpu}] DONE {exp_id} ({dt} min)")
            else:
                tail = ""
                try:
                    tail = "".join(open(run_dir / "train.log").readlines()[-15:])
                except Exception:
                    pass
                (run_dir).mkdir(parents=True, exist_ok=True)
                (run_dir / "FAILED").write_text(f"rc={rc}\n\n{tail}")
                results["failed"].append(exp_id)
                print(f"[gpu{gpu}] FAILED {exp_id} (rc={rc}, {dt} min) -> see FAILED marker")
            del running[gpu]
            free.append(gpu)
            write_state()
        write_state()
        time.sleep(args.poll)

    print(f"\n=== sweep summary === total {len(specs)} | precomplete {done0} | "
          f"done {len(results['done'])} | failed {len(results['failed'])} | "
          f"{round((time.time()-t_start)/60,1)} min")
    if results["failed"]:
        print("FAILED:", results["failed"])
    write_state()


if __name__ == "__main__":
    main()
