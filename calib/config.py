"""calib.config — experiment configuration, seeding, and run-directory bookkeeping.

Every run takes a single resolved config and a seed, and logs the resolved config,
git commit and library versions into its output directory.

Design goals:
  * One dataclass tree describes a full (model x dataset x method x ft x seed) run.
  * Configs load from YAML/JSON and merge with CLI-style dotted overrides.
  * `init_run` freezes the resolved config + an environment snapshot (git SHA,
    python, platform, key library versions, full pip freeze) into the run dir.
  * `write_results` emits results.json in the schema of `empty_results`; callers
    pass real measurements only.
"""

from __future__ import annotations

import dataclasses
import json
import os
import platform
import random
import subprocess
import sys
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

try:
    import yaml  # PyYAML ships as a transformers dependency
except Exception:  # pragma: no cover - yaml is expected to be present
    yaml = None


# --------------------------------------------------------------------------- #
# Seeding
# --------------------------------------------------------------------------- #
def set_global_seed(seed: int, deterministic: bool = False) -> None:
    """Seed python / numpy / torch / transformers.

    RL sampling remains stochastic across hardware even with seeds set, which is
    why every configuration is run with several seeds. `deterministic=True` additionally
    forces cuDNN determinism for the non-RL (eval, GMM-fit) paths.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except Exception:
        pass
    try:
        from transformers import set_seed as _hf_set_seed

        _hf_set_seed(seed)
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# Model-name aliasing
# --------------------------------------------------------------------------- #
# Short, filesystem-safe aliases used in exp_id; HF id used for loading.
MODEL_ALIASES: Dict[str, str] = {
    "facebook/bart-base": "bart-base",
    "google-t5/t5-base": "t5-base",
    "t5-base": "t5-base",
    "google/flan-t5-base": "flan-t5-base",
    "gpt2": "gpt2",
    "Qwen/Qwen2.5-0.5B": "qwen2.5-0.5b",
    "Qwen/Qwen2.5-1.5B": "qwen2.5-1.5b",
    "Qwen/Qwen2-0.5B": "qwen2-0.5b",
    "facebook/opt-350m": "opt-350m",
    "EleutherAI/pythia-410m": "pythia-410m",
    "HuggingFaceTB/SmolLM2-360M": "smollm2-360m",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0": "tinyllama-1.1b",
    "allenai/OLMo-2-0425-1B-Instruct": "olmo2-1b-instruct",
}

# Best-effort family hint; "auto" lets the model wrapper detect from config.
ENCODER_DECODER_HINTS = ("bart", "t5")


def sanitize_model_name(name: str) -> str:
    if name in MODEL_ALIASES:
        return MODEL_ALIASES[name]
    return name.split("/")[-1].lower()


# --------------------------------------------------------------------------- #
# Config dataclasses
# --------------------------------------------------------------------------- #
@dataclass
class GenConfig:
    max_new_tokens: int = 32
    min_new_tokens: int = 1
    do_sample: bool = True
    top_k: int = 0
    top_p: float = 1.0
    num_beams: int = 1


@dataclass
class EntropyReward:
    """Entropy-aware reward (R_id / R_ood). The experiment configs set the weights.

    Contrastive / z-score / EMA shaping is available but off by default, exposed
    as ablation knobs.
    """
    h0: float = 2.0
    lambda_q: float = 1.0
    lambda_c: float = 0.2
    lambda_e: float = 0.2
    lambda_r: float = 0.5          # REFUSE-token reward weight
    beta: float = 1.0             # 1.0 => pure entropy OOD reward; <1 mixes refusal
    tau_min: float = 0.5
    tau_max: float = 2.5
    # --- ablation-only shaping (paper-faithful default = all off) ---
    use_contrastive: bool = False
    margin: float = 0.7
    normalize_rewards: bool = False
    use_ema: bool = False
    ema_alpha: float = 0.01
    use_refuse: bool = False


@dataclass
class DistanceReward:
    """DARL reward + GMM settings."""
    n_components: int = 8          # K; ablate over {1,4,8,16}
    lambda_d: float = 0.5          # ID: pull toward manifold (hinge above tau_d)
    lambda_repel: float = 0.5      # OOD: reward distance up to `margin` (repulsion)
    margin: float = 3.0            # OOD distance reward cap (in units of tau_d)
    lambda_e: float = 0.2
    tau_d: float = 0.0             # ID distance hinge threshold (set from ID quantile if <=0)
    tau_quantile: float = 0.95     # quantile of held-out ID d_min that sets tau_d
    tau_e: float = 2.0             # ID entropy hinge threshold
    k_sync: int = 2               # re-fit target GMM every K_sync epochs
    dual_gmm: bool = True          # anchor + target (False => single GMM ablation)
    use_ema: bool = True           # EMA covariance refresh between hard syncs
    ema_alpha: float = 0.99        # weight on previous moments
    reg_covar: float = 1e-4
    clamp_dmin: float = 1e8        # cap d_min only against extreme far-OOD outliers
    embed_space: str = "concat"    # concat | encoder | decoder (input / label half of the embedding)
    score_gmm: str = "anchor"      # evaluation d_min: anchor | dual (min over anchor and target)
    accept_quantile: float = 0.5   # "accepted roll-out" = ID reward above this batch quantile


@dataclass
class PeftConfig:
    regime: str = "full"           # full | lora | prompt | prefix
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    num_virtual_tokens: int = 20   # prompt / prefix tuning
    adapter_lr: Optional[float] = None   # RL-phase adapter LR; None = train.lr * backbone_lr_scale
    warm_start_epochs: int = 0     # prompt / prefix: fit the new adapter to the SFT targets first
    warm_start_lr: float = 1e-2


# Policy-gradient estimators for entropy_rl. "reinforce" is an alias of
# "self_critical".
RL_ALGOS = ("self_critical", "reinforce", "grpo", "reinforce_pp", "ppo")
DISTANCE_RL_ALGOS = ("self_critical", "reinforce", "grpo")
RL_METHODS = ("entropy_rl", "distance_rl", "combined")
EMBED_SPACES = ("concat", "encoder", "decoder")
SCORE_GMMS = ("anchor", "dual")


@dataclass
class TrainConfig:
    rl_algo: str = "self_critical"  # entropy_rl: any of RL_ALGOS; distance_rl / combined: DISTANCE_RL_ALGOS
    lr: float = 1e-5
    backbone_lr_scale: float = 0.1  # phase-2 backbone LR = lr * this
    batch_size: int = 32
    mini_batch_size: int = 16
    ppo_epochs: int = 4            # updates per sampled batch (ppo | grpo | reinforce_pp)
    group_size: int = 4            # grpo: samples per prompt (G)
    clip_range: float = 0.2        # grpo | reinforce_pp: importance-ratio clip
    rl_epochs: int = 4             # passes over the RL dataset
    warmup_head_steps: int = 50    # phase-1: train temp head / adapter only
    init_kl_coef: float = 0.1
    target_kl: float = 0.1
    adap_kl_ctrl: bool = True
    # SFT (cached per model x dataset x seed, shared across methods)
    sft_epochs: int = 3
    sft_lr: float = 5e-5
    sft_batch_size: int = 16


@dataclass
class ExperimentConfig:
    # --- identity axes ---
    model: str = "facebook/bart-base"
    model_family: str = "auto"     # auto | encoder_decoder | decoder_only
    dataset: str = "clinc150"
    method: str = "entropy_rl"     # entropy_rl | distance_rl | combined | baselines
    ft_regime: str = "full"        # mirrors PeftConfig.regime; kept on the axis for exp_id
    seed: int = 0

    # --- io ---
    output_root: str = "runs"
    cache_dir: str = "cache_dir"
    sft_cache_root: str = "sft_cache"

    # --- data framing ---
    task_token: str = "TASK_INTENT_CLASSIFICATION"
    max_input_len: int = 128
    max_target_len: int = 32
    id_sample_size: int = 1000     # ID examples sampled for RL (OOD balanced to match)

    # --- smoke ---
    smoke: bool = False
    smoke_size: int = 50
    smoke_rl_steps: int = 5

    # --- hyperparameter tuning ---
    # holdout_val: carve validation splits out of the TRAIN data and evaluate on them,
    # so the test splits are never seen while tuning (calib.data.holdout_split).
    holdout_val: bool = False
    val_size: int = 600
    variant: str = ""              # name of a tier `variants` entry (overrides applied)

    # --- nested ---
    gen: GenConfig = field(default_factory=GenConfig)
    entropy: EntropyReward = field(default_factory=EntropyReward)
    distance: DistanceReward = field(default_factory=DistanceReward)
    peft: PeftConfig = field(default_factory=PeftConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    # populated at resolve time
    exp_id: str = ""

    # ----------------------------------------------------------------- #
    @property
    def model_alias(self) -> str:
        return sanitize_model_name(self.model)

    def compute_exp_id(self) -> str:
        # non-default estimators get their own run dir: ...__entropy_rl-grpo__...
        method = self.method
        if method in RL_METHODS and self.train.rl_algo not in ("self_critical", "reinforce"):
            method = f"{method}-{self.train.rl_algo}"
        run_id = f"{self.model_alias}__{self.dataset}__{method}__{self.ft_regime}__s{self.seed}"
        if self.variant:
            run_id += f"__v-{self.variant}"
        if self.holdout_val:      # a validation run must never be mistaken for a test run
            run_id = f"val__{run_id}"
        # a smoke run must never be mistaken for the completed real run
        return f"smoke__{run_id}" if self.smoke else run_id

    @property
    def run_dir(self) -> Path:
        return Path(self.output_root) / (self.exp_id or self.compute_exp_id())


# --------------------------------------------------------------------------- #
# (de)serialization
# --------------------------------------------------------------------------- #
def _build(dc_type, data: Dict[str, Any]):
    """Recursively build a dataclass from a dict, rejecting unknown keys loudly.

    `from __future__ import annotations` makes field types strings, so we resolve
    them with get_type_hints to detect nested dataclasses.
    """
    if not is_dataclass(dc_type):
        return data
    from typing import get_type_hints

    hints = get_type_hints(dc_type)
    field_names = {f.name for f in fields(dc_type)}
    kwargs: Dict[str, Any] = {}
    for key, val in (data or {}).items():
        if key not in field_names:
            raise KeyError(
                f"Unknown config key '{key}' for {dc_type.__name__}. "
                f"Allowed: {sorted(field_names)}"
            )
        ftype = hints.get(key)
        if is_dataclass(ftype) and isinstance(val, dict):
            kwargs[key] = _build(ftype, val)
        else:
            kwargs[key] = val
    return dc_type(**kwargs)


def config_to_dict(cfg: ExperimentConfig) -> Dict[str, Any]:
    return dataclasses.asdict(cfg)


def config_from_dict(d: Dict[str, Any]) -> ExperimentConfig:
    """Build a resolved ExperimentConfig from a nested dict (rejects unknown keys)."""
    return _finalize(_build(ExperimentConfig, dict(d or {})))


def _finalize(cfg: ExperimentConfig) -> ExperimentConfig:
    if cfg.train.rl_algo not in RL_ALGOS:
        raise ValueError(f"Unknown train.rl_algo '{cfg.train.rl_algo}'. Allowed: {list(RL_ALGOS)}")
    if cfg.distance.embed_space not in EMBED_SPACES:
        raise ValueError(f"Unknown distance.embed_space '{cfg.distance.embed_space}'. "
                         f"Allowed: {list(EMBED_SPACES)}")
    if cfg.method in ("distance_rl", "combined") and cfg.distance.embed_space == "encoder":
        # the input half of the embedding does not depend on the generated response, so
        # sampled and greedy roll-outs get the same d_min and the distance reward cancels
        # out of the advantage
        raise ValueError("distance.embed_space='encoder' gives distance_rl/combined no distance "
                         "signal; use 'concat' or 'decoder'")
    if cfg.distance.score_gmm not in SCORE_GMMS:
        raise ValueError(f"Unknown distance.score_gmm '{cfg.distance.score_gmm}'. "
                         f"Allowed: {list(SCORE_GMMS)}")
    if cfg.method in ("distance_rl", "combined") and cfg.train.rl_algo not in DISTANCE_RL_ALGOS:
        raise ValueError(f"{cfg.method} supports train.rl_algo in {list(DISTANCE_RL_ALGOS)}, "
                         f"not '{cfg.train.rl_algo}'")
    if cfg.ft_regime == "full" and cfg.peft.adapter_lr is not None:
        raise ValueError("peft.adapter_lr applies to an adapter regime (lora | prompt | prefix), "
                         "not ft_regime 'full'")
    if cfg.peft.warm_start_epochs and cfg.ft_regime not in ("prompt", "prefix"):
        raise ValueError("peft.warm_start_epochs applies to ft_regime 'prompt' or 'prefix' only")
    cfg.exp_id = cfg.compute_exp_id()
    # keep the ft axis and the peft regime in sync
    if cfg.peft.regime != cfg.ft_regime:
        cfg.peft.regime = cfg.ft_regime
    return cfg


def config_for_run(base: Optional[Dict[str, Any]], *, model: str, dataset: str, method: str,
                   ft_regime: str = "full", seed: int = 0, rl_algo: Optional[str] = None,
                   overrides: Optional[Dict[str, Any]] = None, **extra: Any) -> ExperimentConfig:
    """Merge a tier's `base` block with one point of its axes. Shared by the sweep
    launcher and the single-run entry point so both resolve the same exp_id.
    `overrides` are the dotted keys of a tier variant, applied last."""
    import copy

    d = copy.deepcopy(dict(base or {}))
    d.update(model=model, dataset=dataset, method=method, ft_regime=ft_regime, seed=seed, **extra)
    if rl_algo:
        d.setdefault("train", {})["rl_algo"] = rl_algo
    if overrides:
        d = _apply_overrides(d, copy.deepcopy(overrides))
    return config_from_dict(d)


def _apply_overrides(d: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Apply dotted overrides, e.g. {'train.lr': 2e-5, 'entropy.lambda_c': 0.3}."""
    for dotted, val in overrides.items():
        parts = dotted.split(".")
        node = d
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = val
    return d


def load_config(
    path: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> ExperimentConfig:
    """Load a YAML/JSON config (optional) and apply dotted overrides."""
    raw: Dict[str, Any] = {}
    if path:
        text = Path(path).read_text()
        if path.endswith((".yaml", ".yml")):
            if yaml is None:
                raise RuntimeError("PyYAML not available to read a .yaml config")
            raw = yaml.safe_load(text) or {}
        else:
            raw = json.loads(text)
    if overrides:
        raw = _apply_overrides(raw, overrides)
    return _finalize(_build(ExperimentConfig, raw))


# --------------------------------------------------------------------------- #
# Environment snapshot
# --------------------------------------------------------------------------- #
def _git_sha() -> Optional[str]:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
                cwd=str(Path(__file__).resolve().parent),
            )
            .decode()
            .strip()
        )
    except Exception:
        return None


def _lib_versions() -> Dict[str, str]:
    import importlib.metadata as m

    out: Dict[str, str] = {}
    for p in [
        "torch", "transformers", "trl", "peft", "datasets", "accelerate",
        "evaluate", "scikit-learn", "numpy", "scipy", "wandb",
    ]:
        try:
            out[p] = m.version(p)
        except Exception:
            out[p] = "MISSING"
    return out


def env_snapshot() -> Dict[str, Any]:
    snap: Dict[str, Any] = {
        "git_sha": _git_sha(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "argv": sys.argv,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "libs": _lib_versions(),
    }
    try:
        import torch

        snap["torch_cuda"] = torch.cuda.is_available()
        snap["n_gpu"] = torch.cuda.device_count()
        if torch.cuda.is_available():
            snap["gpu_name"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return snap


def _pip_freeze() -> str:
    try:
        return subprocess.check_output(
            [sys.executable, "-m", "pip", "freeze"], stderr=subprocess.DEVNULL
        ).decode()
    except Exception:
        return ""


# --------------------------------------------------------------------------- #
# Run directory lifecycle
# --------------------------------------------------------------------------- #
def init_run(cfg: ExperimentConfig, freeze_pip: bool = True) -> Path:
    """Create runs/<exp_id>/, freeze config.json + env.json (+ pip_freeze.txt)."""
    if not cfg.exp_id:
        cfg.exp_id = cfg.compute_exp_id()
    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "plots").mkdir(exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(config_to_dict(cfg), indent=2))
    (run_dir / "env.json").write_text(json.dumps(env_snapshot(), indent=2))
    if freeze_pip:
        (run_dir / "pip_freeze.txt").write_text(_pip_freeze())
    return run_dir


def is_run_complete(cfg: ExperimentConfig) -> bool:
    """A run is idempotent: complete iff results.json exists and parses."""
    rp = cfg.run_dir / "results.json"
    if not rp.exists():
        return False
    try:
        json.loads(rp.read_text())
        return True
    except Exception:
        return False


def empty_results(cfg: ExperimentConfig) -> Dict[str, Any]:
    """results.json skeleton. Values stay None until real measurements are written."""
    return {
        "exp_id": cfg.exp_id or cfg.compute_exp_id(),
        "model": cfg.model,
        "dataset": cfg.dataset,
        "method": cfg.method,
        "ft_regime": cfg.ft_regime,
        "seed": cfg.seed,
        "ood": {"auroc": None, "aupr_in": None, "aupr_out": None, "fpr95": None},
        "calibration": {"ece": None, "inf_ece": None, "brier": None, "nll": None},
        "selective": {"aurc": None, "e_aurc": None, "cov_at_risk5": None},
        "quality": {"accuracy": None, "macro_f1": None, "bleu": None, "rougeL": None},
        "diagnostics": {
            "id_entropy_mean": None, "ood_entropy_mean": None,
            "entropy_gap": None, "spearman_dmin_ppl": None,
        },
        "trainable_params": None, "trainable_pct": None, "infer_latency_ms": None,
        "git_sha": _git_sha(),
        "config": config_to_dict(cfg),
    }


def write_results(run_dir: Path, results: Dict[str, Any]) -> Path:
    rp = Path(run_dir) / "results.json"
    rp.write_text(json.dumps(results, indent=2, default=float))
    return rp
