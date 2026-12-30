"""The parameter-efficient RL regimes must actually train their adapters.

Before this fix the adapter shared the backbone learning rate (lr * backbone_lr_scale,
~1e-6): LoRA RL never moved (KL to the reference stayed 0.0000 in every logged step), and
a freshly initialised prompt/prefix adapter sat on top of the SFT model and broke it from
step 0 (GPT-2 ID quality 0.00 before any RL update).

  pytest tests/test_peft_regimes.py
"""

import json
import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from calib.config import load_config  # noqa: E402
from test_rl_algos import _bundle, _cfg, _save_tiny_checkpoint, _tokenizer  # noqa: E402


def _tiny(family, path):
    """The shared tiny checkpoint, except T5 gets d_kv = d_model / heads as every real T5
    has: PEFT prefix tuning sizes its key/values from d_model / heads."""
    if family != "encoder_decoder":
        return _save_tiny_checkpoint(family, path)
    from transformers import T5Config, T5ForConditionalGeneration
    tok, n_vocab = _tokenizer()
    torch.manual_seed(0)
    T5ForConditionalGeneration(T5Config(
        vocab_size=n_vocab, d_model=32, d_kv=16, d_ff=64, num_layers=2, num_heads=2,
        pad_token_id=0, eos_token_id=1, decoder_start_token_id=0)).save_pretrained(path)
    tok.save_pretrained(path)
    return str(path)


def _peft_cfg(sft, tmp_path, regime, **extra):
    cfg = _cfg(sft, tmp_path, "self_critical")
    d = {"model": sft, "dataset": "clinc150", "method": "entropy_rl", "seed": 0,
         "ft_regime": regime, "smoke": True, "smoke_rl_steps": 3, "max_input_len": 16,
         "max_target_len": 4, "cache_dir": cfg.cache_dir, "output_root": cfg.output_root,
         "train.batch_size": 8, "train.mini_batch_size": 4, "train.warmup_head_steps": 0,
         "train.lr": 1e-5, "train.backbone_lr_scale": 0.1, "peft.num_virtual_tokens": 4,
         "peft.lora_r": 4, "peft.lora_alpha": 8, "peft.lora_dropout": 0.0}
    d.update(extra)
    return load_config(overrides=d)


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #
def test_defaults_keep_the_old_behaviour(tmp_path):
    cfg = _peft_cfg("gpt2", tmp_path, "lora")
    assert cfg.peft.adapter_lr is None and cfg.peft.warm_start_epochs == 0


@pytest.mark.parametrize("regime,key,val", [("full", "peft.adapter_lr", 1e-4),
                                            ("full", "peft.warm_start_epochs", 2),
                                            ("lora", "peft.warm_start_epochs", 2)])
def test_settings_that_would_silently_do_nothing_are_rejected(tmp_path, regime, key, val):
    with pytest.raises(ValueError):
        _peft_cfg("gpt2", tmp_path, regime, **{key: val})


# --------------------------------------------------------------------------- #
# optimizer groups
# --------------------------------------------------------------------------- #
class _Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.temperature_head = torch.nn.Linear(2, 1)
        self.body = torch.nn.Linear(2, 2)
        self.frozen = torch.nn.Linear(2, 2)
        self.frozen.requires_grad_(False)


@pytest.mark.parametrize("regime,adapter_lr,expect", [("full", None, 1e-6), ("lora", None, 1e-6),
                                                      ("lora", 3e-4, 3e-4), ("prompt", 1e-3, 1e-3)])
def test_adapter_group_gets_adapter_lr_and_head_keeps_lr(tmp_path, regime, adapter_lr, expect):
    from calib.models.peft import rl_param_groups
    extra = {} if adapter_lr is None else {"peft.adapter_lr": adapter_lr}
    cfg = _peft_cfg("gpt2", tmp_path, regime, **extra)
    m = _Toy()
    groups, backbone = rl_param_groups(cfg, m)
    assert groups[0]["lr"] == pytest.approx(1e-5)
    assert groups[1]["lr"] == pytest.approx(expect)
    assert {id(p) for p in groups[0]["params"]} == {id(p) for p in m.temperature_head.parameters()}
    assert {id(p) for p in backbone} == {id(p) for p in m.body.parameters()}   # frozen excluded


@pytest.mark.parametrize("path", ["calib/rl/entropy_trainer.py", "calib/rl/distance_trainer.py"])
def test_both_trainers_build_their_groups_with_the_shared_helper(path):
    src = open(os.path.join(ROOT, path)).read()
    assert "rl_param_groups(" in src
    assert "lr * cfg.train.backbone_lr_scale" not in src


# --------------------------------------------------------------------------- #
# LoRA RL moves with adapter_lr
# --------------------------------------------------------------------------- #
def _lora_delta(tmp_path, adapter_lr, method):
    from calib.models import load_temp_value_model
    from calib.rl import run_distance_rl, run_entropy_rl
    sft = _save_tiny_checkpoint("decoder_only", tmp_path / "sft")
    extra = {"method": method}
    if adapter_lr is not None:
        extra["peft.adapter_lr"] = adapter_lr
    if method != "entropy_rl":
        extra.update({"distance.n_components": 2})
    cfg = _peft_cfg(sft, tmp_path, "lora", **extra)
    torch.manual_seed(0)
    out = str(tmp_path / f"rl-{adapter_lr}")
    if method == "entropy_rl":
        run_entropy_rl(cfg, sft, bundle=_bundle(), out_dir=out)
    else:
        run_distance_rl(cfg, sft, bundle=_bundle(), out_dir=out, combined=(method == "combined"),
                        anchor_fit_size=12)
    base, _ = load_temp_value_model(sft, family="decoder_only")
    after, _ = load_temp_value_model(out, family="decoder_only")
    b, a = base.pretrained_model.state_dict(), after.pretrained_model.state_dict()
    return max((a[k] - b[k]).abs().max().item() for k in a if k in b and a[k].is_floating_point())


@pytest.mark.parametrize("method", ["entropy_rl", "distance_rl"])
def test_lora_with_adapter_lr_moves_the_merged_weights_far_more(tmp_path, method):
    """3 Adam steps move LoRA's B matrix by ~lr per step, so the merged weights change by
    O(lr): ~1e-6 at the old backbone rate, ~1e-2 at adapter_lr."""
    old = _lora_delta(tmp_path / "old", None, method)
    new = _lora_delta(tmp_path / "new", 1e-2, method)
    assert new > 1e-3
    assert new > 100 * old


# --------------------------------------------------------------------------- #
# soft-prompt warm start
# --------------------------------------------------------------------------- #
def test_sft_example_encoding_matches_the_sft_recipe(tmp_path):
    from calib.framing import build_input, causal_target
    from calib.train.sft import encode_sft_example
    tok, _ = _tokenizer()
    cfg = _peft_cfg("gpt2", tmp_path, "prompt")
    dec = encode_sft_example(tok, "book a flight", "alpha", cfg, "decoder_only")
    p = tok(build_input(cfg.task_token, "book a flight", "decoder_only"))["input_ids"]
    t = tok(causal_target("alpha"), add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    assert dec == {"input_ids": p + t, "labels": [-100] * len(p) + t}
    enc = encode_sft_example(tok, "book a flight", "alpha", cfg, "encoder_decoder")
    assert enc["input_ids"] == tok(build_input(cfg.task_token, "book a flight"))["input_ids"]
    assert enc["labels"] == tok(text_target="alpha")["input_ids"]


@pytest.mark.parametrize("family", ["encoder_decoder", "decoder_only"])
@pytest.mark.parametrize("regime", ["prompt", "prefix"])
def test_warm_start_fits_only_the_adapter_and_lowers_id_nll(tmp_path, family, regime):
    from peft import PrefixTuningConfig, PromptTuningConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM
    from calib.models.peft import _task_type
    from calib.train.sft import warm_start_adapter
    sft = _tiny(family, tmp_path / "sft")
    cfg = _peft_cfg(sft, tmp_path, regime, **{"peft.warm_start_epochs": 3,
                                             "peft.warm_start_lr": 3e-2, "smoke": False})
    cls = AutoModelForSeq2SeqLM if family == "encoder_decoder" else AutoModelForCausalLM
    torch.manual_seed(0)
    pc = (PromptTuningConfig if regime == "prompt" else PrefixTuningConfig)(
        task_type=_task_type(family), num_virtual_tokens=4)
    model = get_peft_model(cls.from_pretrained(sft), pc)
    base_before = {k: v.clone() for k, v in model.get_base_model().state_dict().items()}
    tok, _ = _tokenizer()
    stats = warm_start_adapter(model, tok, _bundle().id_train, cfg, family, "cpu")
    assert stats["nll_after"] < stats["nll_before"]
    assert stats["epochs"] == 3 and stats["lr"] == pytest.approx(3e-2)
    after = model.get_base_model().state_dict()
    assert all(torch.equal(base_before[k], after[k]) for k in after)


def test_rl_starts_from_the_warm_adapter_with_policy_equal_to_reference(tmp_path, monkeypatch):
    """The reference must copy the warmed adapter (KL 0 at step 0) and rl_meta must record
    the warm start."""
    import calib.rl.entropy_trainer as et
    from calib.rl import run_entropy_rl
    sft = _save_tiny_checkpoint("decoder_only", tmp_path / "sft")
    cfg = _peft_cfg(sft, tmp_path, "prompt", **{"peft.warm_start_epochs": 2,
                                               "peft.warm_start_lr": 3e-2})
    seen = {}
    real = et._self_critical_train

    def spy(cfg_, model, ref_model, *a, **k):
        seen["policy"] = {n: v.clone() for n, v in model.pretrained_model.state_dict().items()}
        seen["ref"] = {n: v.clone() for n, v in ref_model.pretrained_model.state_dict().items()}
        return real(cfg_, model, ref_model, *a, **k)

    monkeypatch.setattr(et, "_self_critical_train", spy)
    torch.manual_seed(0)
    out = run_entropy_rl(cfg, sft, bundle=_bundle(), out_dir=str(tmp_path / "rl"))
    assert seen["policy"].keys() == seen["ref"].keys()
    assert all(torch.equal(seen["policy"][k], seen["ref"][k]) for k in seen["policy"])
    meta = json.load(open(os.path.join(out, "rl_meta.json")))
    ws = meta["warm_start"]
    assert ws["epochs"] == 1          # smoke runs warm-start for one epoch
    assert ws["nll_after"] < ws["nll_before"]


# --------------------------------------------------------------------------- #
# tier generation (scripts/make_peft_tiers.py)
# --------------------------------------------------------------------------- #
def _gen():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import make_peft_tiers
    import yaml
    choice = yaml.safe_load(open(os.path.join(ROOT, "configs", "tuned_choice.yaml")))
    src = yaml.safe_load(open(os.path.join(ROOT, "configs", "tier1.yaml")))
    return make_peft_tiers, choice, src


@pytest.mark.parametrize("kind,n_runs,regimes", [("lora", 48, {"lora"}),
                                                 ("soft", 24, {"prompt", "prefix"})])
def test_tune_tiers_are_the_tuned_setting_plus_only_adapter_keys(kind, n_runs, regimes):
    from run_sweep import expand_specs, spec_cfg
    from select_tuned import family_of
    g, choice, src = _gen()
    tier = g.tune_tier(src, kind, choice)
    specs = expand_specs(tier)
    cfgs = [spec_cfg(tier, s) for s in specs]
    assert len({c.exp_id for c in cfgs}) == len(specs) == n_runs
    assert {c.ft_regime for c in cfgs} == regimes
    assert all(c.holdout_val and c.seed == 0 for c in cfgs)
    grid = g.adapter_grid(kind)
    for v in tier["axes"]["variants"]:
        (m,), (model,) = v["methods"], v["models"]
        tuned = choice[f"{m}/{family_of(model)}"]["overrides"]
        assert {k: x for k, x in v["overrides"].items() if not k.startswith("peft.")} == tuned
        assert {k: x for k, x in v["overrides"].items() if k.startswith("peft.")} in grid


def test_final_tier_takes_the_best_validation_adapter_and_pairs_with_the_tuned_full_runs():
    from run_sweep import expand_specs, spec_cfg
    g, choice, src = _gen()
    names = [v["name"] for v in g.tune_variants("lora", choice)
             if v["methods"] == ["entropy_rl"] and v["models"] == ["gpt2"]]
    rows = []
    for i, n in enumerate(names):          # variant 2 has the best mean over the two datasets
        for ds, auc in (("clinc150", 0.90 + 0.01 * (i == 2)), ("banking77", 0.80 + 0.02 * (i == 2))):
            rows.append({"variant": n, "holdout_val": True, "near": auc, "ft_regime": "lora",
                         "method": "entropy_rl", "model": "gpt2", "dataset": ds})
    rows.append({"variant": names[0], "holdout_val": False, "near": 0.99, "ft_regime": "lora",
                 "method": "entropy_rl", "model": "gpt2", "dataset": "clinc150"})   # test split: ignored
    picks = g.pick(rows, "lora", choice)
    assert picks[("lora", "entropy_rl", "decoder_only")][0] == g.adapter_grid("lora")[2]
    tier = g.final_tier(src, "lora", choice, picks)
    cfgs = [spec_cfg(tier, s) for s in expand_specs(tier)]
    assert sorted((c.dataset, c.seed) for c in cfgs) == sorted(
        (d, s) for d in ("clinc150", "banking77") for s in g.FINAL_SEEDS)
    c = cfgs[0]
    assert (c.ft_regime, c.holdout_val, c.model, c.peft.adapter_lr) == ("lora", False, "gpt2", 3e-4)
    full = yaml_tier("final_tier1.yaml")
    full_ids = {spec_cfg(full, s).exp_id for s in expand_specs(full)}
    assert c.exp_id.replace("__lora__", "__full__") in full_ids
    tuned = choice["entropy_rl/decoder_only"]["overrides"]
    assert (c.train.lr, c.train.backbone_lr_scale, c.train.rl_epochs) == (
        tuned["train.lr"], tuned["train.backbone_lr_scale"], tuned["train.rl_epochs"])


def yaml_tier(name):
    import yaml
    return yaml.safe_load(open(os.path.join(ROOT, "configs", name)))
