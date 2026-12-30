#!/usr/bin/env bash
# run_all.sh — one command: local configs -> download models+datasets -> smoke -> sweeps -> aggregate.
#
# Usage:
#   ./run_all.sh                     # tier1 (the untuned grid: 4 models x 2 datasets x 4 methods x 3 seeds)
#   ./run_all.sh final_tier1 grpo_final_tier1   # specific tiers (see configs/*.yaml and README.md)
#   ./run_all.sh tables              # every test tier behind Tables 1-6 except OLMo-2 (README: Reproducing the tables)
#   ./run_all.sh olmo                # the OLMo-2 test tiers (needs requirements-newmodels.txt)
#
# Knobs (env vars, all optional — nothing is hardcoded to any machine):
#   DATA_ROOT=/big/disk/ood   where cache_dir/, sft_cache/, runs/ live   (default: ./data)
#   GPUS=0,1,2                comma-separated GPU ids for the sweep      (default: 0)
#   SMOKE=1                   run the sweeps in 50-example smoke mode (separate runs dir, ~min/run)
#   SKIP_SMOKE=1              skip the single end-to-end smoke check before the real sweep
#   OFFLINE=1                 (default) everything after the pre-download runs with the Hugging
#                              Face Hub offline, so concurrent runs never query it (rate limits)
#   PREFETCH=0                skip the pre-download too (the cache under DATA_ROOT is already
#                              complete, e.g. a restarted job): the job makes no Hub requests
#   MAX_RUNS=N                cap each tier to its first N specs (real data/model size, NOT
#                              --smoke's 50-example mode) -- a "does this tier's real code path
#                              work at all" dry run per tier before committing to its full
#                              compute. Writes real results.json rows under the normal runs/
#                              dir (NOT runs_smoke/), so re-running the same tier without
#                              MAX_RUNS afterwards correctly resumes/skips those N as done.
#   DEDUPE_SEEDS=1             real-data dry run that touches every unique (model,dataset,
#                              method,ft_regime,rl_algo,variant) combo in each tier exactly
#                              once (its lowest seed only), skipping the other seeds -- unlike
#                              MAX_RUNS=1 (which only ever reaches the FIRST method/combo in a
#                              multi-method tier), this exercises every real code path once.
#                              Combine with MAX_RUNS to further cap the deduped list.
#
# Everything is idempotent: a run whose results.json exists is skipped, so re-running
# this script resumes where it left off.
set -euo pipefail
cd "$(dirname "$0")"

if [ $# -eq 0 ]; then TIERS=(tier1); else TIERS=("$@"); fi
if [ "${TIERS[0]}" = "tables" ]; then
  TIERS=(final_tier1 final_tier_decoder_extra final_tier_massive
         grpo_final_tier1 grpo_final_tier_decoder_extra grpo_final_tier_massive
         tier1 tier3_rlalgo
         tier_peft_lora tier_peft_prompt tier_peft_prefix grpo_tier_peft_lora grpo_tier_peft_prompt grpo_tier_peft_prefix)
elif [ "${TIERS[0]}" = "olmo" ]; then
  TIERS=(final_tier_olmo final_tier_massive_olmo grpo_final_tier_olmo grpo_final_tier_massive_olmo)
fi
DATA_ROOT="${DATA_ROOT:-$PWD/data}"
GPUS="${GPUS:-0}"
export OOD_CACHE_DIR="$DATA_ROOT/cache_dir"
export OOD_SFT_CACHE="$DATA_ROOT/sft_cache"
export HF_HOME="$OOD_CACHE_DIR"
export HF_DATASETS_CACHE="$OOD_CACHE_DIR"
RUNS_DIR="$DATA_ROOT/runs"
mkdir -p "$OOD_CACHE_DIR" "$OOD_SFT_CACHE" "$RUNS_DIR" configs/local
echo "tiers: ${TIERS[*]} | data: $DATA_ROOT | gpus: $GPUS"

echo "== 1/5 environment check =="
python - <<'PY'
import importlib.util, sys
missing = [m for m in ("torch","transformers","trl","peft","datasets","sklearn","pandas","yaml")
           if importlib.util.find_spec(m) is None]
if missing:
    sys.exit("Missing packages: " + ", ".join(missing) + "\nInstall first (see README):\n"
             "  pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124\n"
             "  pip install -r requirements.txt")
import torch
print("torch", torch.__version__, "| cuda:", torch.cuda.is_available(), "| gpus:", torch.cuda.device_count())
PY

echo "== 2/5 local tier configs (paths -> $DATA_ROOT) =="
# tier1 is always generated because the smoke check uses its base config
for t in tier1 "${TIERS[@]}"; do
  python - "$t" "$DATA_ROOT" <<'PY'
import os, sys, yaml
t, data_root = sys.argv[1], sys.argv[2]
d = yaml.safe_load(open(f"configs/{t}.yaml"))
b = d.setdefault("base", {})
b["cache_dir"] = os.path.join(data_root, "cache_dir")
b["sft_cache_root"] = os.path.join(data_root, "sft_cache")
b["output_root"] = os.path.join(data_root, "runs")
tmp = f"configs/local/{t}.yaml.{os.getpid()}"
yaml.safe_dump(d, open(tmp, "w"), sort_keys=False)
os.replace(tmp, f"configs/local/{t}.yaml")   # atomic: another shard may be reading it
print(f"  configs/local/{t}.yaml")
PY
done

OFFLINE="${OFFLINE:-1}"
PREFETCH="${PREFETCH:-1}"
go_offline() { export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1; }
if [ "$PREFETCH" != "1" ]; then
  echo "== 3/5 pre-download skipped (PREFETCH=0): Hub offline for the whole job =="
  go_offline
else
echo "== 3/5 pre-download models + datasets (the sweep itself runs HF-offline) =="
python - "${TIERS[@]}" <<'PY'
import sys, yaml
models, datasets = set(), set()
for t in ["tier1"] + sys.argv[1:]:
    y = yaml.safe_load(open(f"configs/local/{t}.yaml"))
    models |= set(y["axes"]["models"]); datasets |= set(y["axes"]["datasets"])
import os
cache = os.environ["OOD_CACHE_DIR"]
from huggingface_hub import snapshot_download
for m in sorted(models):
    # cache_dir must match the cache_dir= every from_pretrained call uses: HF_HOME alone
    # caches under $HF_HOME/hub/..., which the offline sweep (HF_HUB_OFFLINE=1) would not find.
    print("  model:", m); snapshot_download(m, cache_dir=cache)
from calib.data import load_bundle
for ds in sorted(datasets):   # load_bundle also pulls each dataset's near/far-OOD sources
    print("  dataset:", ds); load_bundle(ds, cache, seed=0)
PY
fi
if [ "$OFFLINE" = "1" ]; then go_offline; fi

# with several shards on one DATA_ROOT only shard 0 runs the smoke check: they would all
# write the same runs_smoke/ run directory at once
if [ "${SKIP_SMOKE:-0}" != "1" ] && [ "${SHARD_IDX:-${PET_NODE_RANK:-0}}" = "0" ]; then
  echo "== 4/5 smoke check (one tiny end-to-end run, separate output dir) =="
  CUDA_VISIBLE_DEVICES="${GPUS%%,*}" python train_eval.py --tier configs/local/tier1.yaml \
      --model facebook/bart-base --dataset clinc150 --method distance_rl \
      --ft-regime full --seed 0 --smoke --output-root "$DATA_ROOT/runs_smoke"
else
  echo "== 4/5 smoke check skipped (SKIP_SMOKE=1) =="
fi

echo "== 5/5 sweeps + aggregate =="
SWEEP_ARGS=()
if [ "${SMOKE:-0}" = "1" ]; then
  # smoke sweeps write to a separate dir so they never satisfy idempotency for real runs
  SWEEP_ARGS=(--smoke --output-root "$DATA_ROOT/runs_smoke"); RUNS_DIR="$DATA_ROOT/runs_smoke"
fi
# Multi-node split: when the k8s trainer launches >1 node for this job, each pod gets
# PET_NODE_RANK (0-indexed) and PET_NNODES from the runtime's torchrun-style rendezvous
# env (see k8s/trainjob.template.j2.yaml's numNodes). run_sweep.py's own --shard-idx/
# --num-shards then partitions the grid round-robin (specs[rank::nnodes]) so N nodes each
# work a disjoint slice of the SAME tier/output-root instead of redundantly duplicating
# (or racing on) the whole sweep. Single-node runs are unaffected (PET_NNODES unset -> 1).
# NUM_SHARDS / SHARD_IDX may also be set directly, to split one tier over several
# single-node jobs that share a DATA_ROOT.
if [ "$OFFLINE" = "1" ]; then SWEEP_ARGS+=(--offline); fi
NUM_SHARDS="${NUM_SHARDS:-${PET_NNODES:-1}}"
SHARD_IDX="${SHARD_IDX:-${PET_NODE_RANK:-0}}"
if [ "$NUM_SHARDS" -gt 1 ]; then
  SWEEP_ARGS+=(--shard-idx "$SHARD_IDX" --num-shards "$NUM_SHARDS")
  echo "sharded: this pod is shard $SHARD_IDX/$NUM_SHARDS"
fi
if [ -n "${MAX_RUNS:-}" ]; then
  SWEEP_ARGS+=(--max-runs "$MAX_RUNS")
fi
if [ "${DEDUPE_SEEDS:-0}" = "1" ]; then
  SWEEP_ARGS+=(--dedupe-seeds)
fi
for t in "${TIERS[@]}"; do
  python run_sweep.py --tier "configs/local/$t.yaml" --gpus "$GPUS" ${SWEEP_ARGS[@]+"${SWEEP_ARGS[@]}"}
done
python aggregate.py --runs "$RUNS_DIR" --out "$RUNS_DIR/agg.csv"

echo
echo "Done. New results: $RUNS_DIR/agg.csv"
