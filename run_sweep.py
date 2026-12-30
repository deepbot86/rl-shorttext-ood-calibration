#!/usr/bin/env python
"""run_sweep.py — embarrassingly-parallel sweep over GPUs (one job per GPU).

Expands a tier YAML's axes into run specs, skips any with a complete results.json
(idempotent / resumable), and keeps one subprocess per GPU in flight, each pinned
via CUDA_VISIBLE_DEVICES. Per-run logs go to <output_root>/<exp_id>/train.log; a
failed run gets a FAILED marker (log tail) and does not stop the queue.

  python run_sweep.py --tier configs/tier1.yaml --dry-run       # print the matrix, launch nothing
  python run_sweep.py --tier configs/tier1.yaml                 # full tier
  python run_sweep.py --tier configs/tier1.yaml --max-runs 2    # first 2 runs only
  python run_sweep.py --tier configs/tier1.yaml --gpus 0,1,2,3  # subset of GPUs
  python run_sweep.py --tier configs/tier1.yaml --smoke         # 50-example smoke per run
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
from calib.config import config_for_run

HERE = os.path.dirname(os.path.abspath(__file__))
PYEXE = sys.executable


def variant_overrides(tier: dict, name: str) -> dict:
    """Dotted overrides of the tier variant called `name` ({} for no variant)."""
    if not name:
        return {}
    for v in (tier.get("axes") or {}).get("variants") or []:
        if v["name"] == name:
            return dict(v.get("overrides") or {})
    raise SystemExit(f"tier has no variant named {name!r}")


def _variants_for(tier: dict, method: str, model: str = None):
    """Variant names that apply to (`method`, `model`): a variant may restrict itself
    with `methods: [...]` and `models: [...]`; without a `variants` axis every run is
    the base config."""
    vs = (tier.get("axes") or {}).get("variants")
    if not vs:
        return [None]
    names = [v["name"] for v in vs]      # a null name is the untuned base config
    if len(set(names)) != len(names):
        raise SystemExit(f"duplicate variant names in tier: {names}")
    return [v["name"] or None for v in vs if method in v.get("methods", [method])
            and (model is None or model in v.get("models", [model]))]


def expand_specs(tier: dict):
    """Cartesian product of the tier's axes. `rl_algos` is optional and applies to
    entropy_rl runs only (estimator ablation); without it every run uses
    base.train.rl_algo. `variants` is optional: each named variant applies its dotted
    `overrides` to the base config (restricted to its `methods` if given)."""
    if "axes" not in tier:
        raise SystemExit("not a sweep config: no `axes` block")
    a = tier["axes"]
    specs = []
    for model, dataset, method, ft in itertools.product(
        a["models"], a["datasets"], a["methods"], a["ft_regimes"]
    ):
        algos = a.get("rl_algos", [None]) if method == "entropy_rl" else [None]
        for variant, algo, seed in itertools.product(_variants_for(tier, method, model), algos, a["seeds"]):
            spec = {"model": model, "dataset": dataset, "method": method,
                    "ft_regime": ft, "seed": seed}
            if algo is not None:
                spec["rl_algo"] = algo
            if variant is not None:
                spec["variant"] = variant
            specs.append(spec)
    return specs


def shard_specs(specs, shard_idx: int, num_shards: int):
    """This shard's runs. Runs sharing a fine-tuned checkpoint (model, dataset, seed) go
    to the same shard, so concurrent shards never wait on each other's fine-tuning."""
    if not 0 <= shard_idx < num_shards:
        raise SystemExit(f"shard {shard_idx} out of range for {num_shards} shards")
    groups = sorted({(s["model"], s["dataset"], s["seed"]) for s in specs})
    mine = {g for i, g in enumerate(groups) if i % num_shards == shard_idx}
    return [s for s in specs if (s["model"], s["dataset"], s["seed"]) in mine]


def dedupe_seeds(specs):
    """One run per distinct configuration, at its lowest seed: a cheap real-data pass
    over every code path in a tier."""
    best = {}
    for s in specs:
        key = tuple(sorted((k, v) for k, v in s.items() if k != "seed"))
        if key not in best or s["seed"] < best[key]["seed"]:
            best[key] = s
    return [s for s in specs if best[tuple(sorted((k, v) for k, v in s.items() if k != "seed"))] is s]


def spec_cfg(tier: dict, spec: dict, smoke: bool = False):
    return config_for_run(tier.get("base"), smoke=smoke,
                          overrides=variant_overrides(tier, spec.get("variant", "")), **spec)


def env_for(gpu: int, cache_dir: str, offline: bool):
    e = dict(os.environ)
    e["CUDA_VISIBLE_DEVICES"] = str(gpu)
    e["WANDB_DISABLED"] = "true"
    e["WANDB_MODE"] = "offline"
    e["TOKENIZERS_PARALLELISM"] = "false"
    e["HF_HUB_DISABLE_TELEMETRY"] = "1"
    if offline:
        # with models/datasets already cached, this keeps concurrent jobs from
        # hitting the Hub (revision checks) and tripping its rate limit
        e["HF_HUB_OFFLINE"] = "1"
        e["HF_DATASETS_OFFLINE"] = "1"
        e["TRANSFORMERS_OFFLINE"] = "1"
    e["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    e.setdefault("OPENBLAS_NUM_THREADS", "16")
    cache = os.path.abspath(cache_dir)
    e.setdefault("HF_HOME", cache)
    e.setdefault("HF_DATASETS_CACHE", cache)
    return e


def launch(tier_path: str, spec: dict, gpu: int, run_dir: Path, smoke: bool, env: dict,
           out_root: str = None):
    run_dir.mkdir(parents=True, exist_ok=True)
    log = open(run_dir / "train.log", "w")
    cmd = [PYEXE, os.path.join(HERE, "train_eval.py"), "--tier", tier_path,
           "--model", spec["model"], "--dataset", spec["dataset"],
           "--method", spec["method"], "--ft-regime", spec["ft_regime"],
           "--seed", str(spec["seed"])]
    if spec.get("rl_algo"):
        cmd += ["--rl-algo", spec["rl_algo"]]
    if spec.get("variant"):
        cmd += ["--variant", spec["variant"]]
    if smoke:
        cmd.append("--smoke")
    if out_root:
        cmd += ["--output-root", out_root]
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    return proc, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", required=True)
    ap.add_argument("--gpus", default=None, help="comma-separated GPU ids; default 0-7")
    ap.add_argument("--max-runs", type=int, default=None, help="cap the number of runs launched")
    ap.add_argument("--dry-run", action="store_true",
                    help="resolve and print every run of the tier, then exit without launching")
    ap.add_argument("--offline", action="store_true",
                    help="set HF offline mode for the jobs (models/datasets already cached)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--output-root", dest="output_root", default=None)
    ap.add_argument("--poll", type=float, default=3.0)
    ap.add_argument("--shard-idx", dest="shard_idx", type=int, default=0)
    ap.add_argument("--num-shards", dest="num_shards", type=int, default=1)
    ap.add_argument("--dedupe-seeds", dest="dedupe_seeds", action="store_true")
    args = ap.parse_args()

    with open(args.tier) as f:
        tier = yaml.safe_load(f)
    if args.output_root:
        tier.setdefault("base", {})["output_root"] = args.output_root
    gpus = [int(g) for g in args.gpus.split(",")] if args.gpus else list(range(8))
    specs = expand_specs(tier)
    if args.dedupe_seeds:
        specs = dedupe_seeds(specs)
    if args.num_shards > 1:
        specs = shard_specs(specs, args.shard_idx, args.num_shards)
        print(f"shard {args.shard_idx}/{args.num_shards}: {len(specs)} runs")
        if not specs:
            print("nothing to run in this shard")
            return

    ids = [spec_cfg(tier, s, args.smoke).exp_id for s in specs]
    if len(set(ids)) != len(ids):
        dup = sorted({i for i in ids if ids.count(i) > 1})
        raise SystemExit(f"config resolves several runs to the same run id: {dup[:3]}")

    # idempotent filter
    todo = []
    done0 = 0
    for spec in specs:
        cfg = spec_cfg(tier, spec, args.smoke)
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
    out_root = spec_cfg(tier, specs[0], args.smoke).output_root if specs else "runs"
    if args.dry_run:
        for spec, exp_id, run_dir in todo:
            print(f"  {run_dir}")
        print(f"dry run: {len(todo)} run(s) would be launched under {out_root}/ — nothing started")
        return
    cache_dir = spec_cfg(tier, specs[0], args.smoke).cache_dir if specs else "cache_dir"
    state_name = "sweep_state_smoke" if args.smoke else "sweep_state"
    if args.num_shards > 1:      # shards sharing an output root keep their own state file
        state_name += f".shard{args.shard_idx}"
    state_path = Path(out_root) / f"{state_name}.json"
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
            proc, log = launch(args.tier, spec, gpu, run_dir, args.smoke,
                               env_for(gpu, cache_dir, args.offline), args.output_root)
            running[gpu] = (proc, log, exp_id, spec, time.time())
            print(f"[gpu{gpu}] launch {exp_id}")
        for gpu, (proc, log, exp_id, spec, t0) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            log.close()
            run_dir = Path(spec_cfg(tier, spec, args.smoke).output_root) / exp_id
            ok = (run_dir / "results.json").exists() and rc == 0
            dt = round((time.time() - t0) / 60, 1)
            if ok:
                (run_dir / "FAILED").unlink(missing_ok=True)   # left by an earlier attempt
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
