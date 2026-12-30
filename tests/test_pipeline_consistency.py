"""CPU checks that each stage sees the data and the model the way the other stages do:
the RL subset covers the label set, pooled embeddings and baseline scores do not depend
on padding or on which other examples share a batch, and smoke runs stay apart from
real runs. Tiny randomly initialised models, no downloads."""

import json
import os
import sys

import pytest
import torch
from datasets import Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_rl_algos import LABELS, _bundle, _cfg, _save_tiny_checkpoint  # noqa: E402

from calib.config import config_for_run, is_run_complete, load_config  # noqa: E402
from calib.data import TaskBundle  # noqa: E402


def _load(arch, path, dropout=0.0):
    """(base model in eval mode, tokenizer) for a tiny checkpoint of `arch`."""
    from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

    p = _save_tiny_checkpoint(arch, path)
    tok = AutoTokenizer.from_pretrained(p)
    if arch == "decoder_only":
        cls, kw = AutoModelForCausalLM, dict(resid_pdrop=dropout, embd_pdrop=dropout, attn_pdrop=dropout)
        tok.pad_token = tok.eos_token
    elif arch == "bart":
        cls, kw = AutoModelForSeq2SeqLM, dict(dropout=dropout)
    else:
        cls, kw = AutoModelForSeq2SeqLM, dict(dropout_rate=dropout)
    return cls.from_pretrained(p, **kw).eval(), tok


# --------------------------------------------------------------------------- #
# RL subset
# --------------------------------------------------------------------------- #
def test_rl_subset_is_drawn_across_classes_when_the_train_split_is_sorted_by_class(tmp_path):
    from transformers import AutoTokenizer
    from calib.rl.entropy_trainer import _build_rl_dataset

    names = [f"c{i}" for i in range(6)]
    id_rows = [{"text": "book a flight", "target": n, "is_ood": False} for n in names for _ in range(10)]
    ood_rows = [{"text": "tell me a joke", "target": f"o{i}", "is_ood": True}
                for i in range(6) for _ in range(10)]
    bundle = TaskBundle(name="toy", id_train=Dataset.from_list(id_rows), id_test=None,
                        ood_train=Dataset.from_list(ood_rows), near_ood_test=None,
                        far_ood_test=None, label_names=names)
    sft = _save_tiny_checkpoint("encoder_decoder", tmp_path / "m")
    cfg = _cfg(sft, tmp_path, "self_critical")
    cfg.id_sample_size = 12                     # the first 12 rows hold 2 of the 6 classes

    ds = _build_rl_dataset(cfg, bundle, AutoTokenizer.from_pretrained(sft), "encoder_decoder")
    id_classes = {r["reference"] for r in ds if not r["is_ood"]}
    ood_classes = {r["reference"] for r in ds if r["is_ood"]}
    assert len(ds) == 24
    assert len(id_classes) >= 5 and len(ood_classes) >= 5


# --------------------------------------------------------------------------- #
# KL-to-reference penalty of the self-critical and distance trainers
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("family", ["encoder_decoder", "decoder_only"])
def test_reference_penalty_is_zero_at_the_reference_and_has_its_own_gradient(family, tmp_path):
    from transformers import AutoTokenizer
    from calib.models import load_temp_value_model
    from calib.rl.entropy_trainer import _seq_logprob_and_kl

    p = _save_tiny_checkpoint(family, tmp_path / "m")
    tok = AutoTokenizer.from_pretrained(p)
    if family == "decoder_only":
        tok.padding_side, tok.pad_token = "left", tok.eos_token
    model, _ = load_temp_value_model(p, family=family)
    ref, _ = load_temp_value_model(p, family=family)
    model.eval(); ref.eval()
    enc = tok(["book a flight", "play some music"], padding=True, return_tensors="pt")
    ids, attn = enc["input_ids"], enc["attention_mask"]
    torch.manual_seed(0)
    seqs = model.generate(input_ids=ids, attention_mask=attn, do_sample=True, top_k=0,
                          max_new_tokens=4, min_new_tokens=1, pad_token_id=tok.pad_token_id)

    def run():
        return _seq_logprob_and_kl(model, ref, ids, attn, seqs, family, ids.size(1),
                                   tok.pad_token_id, eos_id=tok.eos_token_id)

    model.train()                                           # as the trainers call it
    _, kl = run()
    assert kl.abs().max().item() < 1e-6                     # policy == reference
    assert model.training                                   # mode is handed back

    torch.manual_seed(1)
    with torch.no_grad():
        for q in model.pretrained_model.parameters():
            q.add_(0.5 * torch.randn_like(q))
    params = [q for q in model.pretrained_model.parameters() if q.requires_grad]
    logp, kl = run()
    assert (kl >= 0).all() and kl.sum().item() > 1e-3       # a penalty, never a bonus
    g_kl = torch.autograd.grad(kl.sum(), params, retain_graph=True, allow_unused=True)
    g_lp = torch.autograd.grad(logp.sum(), params, allow_unused=True)
    diff = sum(float((a - b).abs().sum()) for a, b in zip(g_kl, g_lp) if a is not None)
    assert diff > 1e-3                                      # not just a shifted advantage


# --------------------------------------------------------------------------- #
# pooled embeddings
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("arch", ["encoder_decoder", "bart"])
def test_teacher_forced_encoder_decoder_embedding_does_not_depend_on_the_batch(arch, tmp_path):
    from calib.models import extract_embeddings

    model, tok = _load(arch, tmp_path / "m")
    kw = dict(as_numpy=False, max_input_len=16, max_target_len=8)
    _, alone = extract_embeddings(model, tok, ["book a flight"], targets=["alpha"], **kw)
    _, batched = extract_embeddings(model, tok, ["book a flight", "play some music"],
                                    targets=["alpha", "alpha beta gamma"], **kw)
    assert torch.allclose(alone[0], batched[0], atol=1e-5)


@pytest.mark.parametrize("arch", ["encoder_decoder", "bart"])
def test_generated_encoder_decoder_embedding_does_not_depend_on_the_batch(arch, tmp_path, monkeypatch):
    """Rows that stop early are padded by `generate`; the row that fills the matrix
    must still be pooled through its EOS."""
    from calib.models import extract_embeddings

    model, tok = _load(arch, tmp_path / "m")
    start, pad, eos = model.config.decoder_start_token_id, tok.pad_token_id, tok.eos_token_id
    long_row, short_row = [start, 5, 6, 7, eos], [start, 5, eos, pad, pad]
    texts = ["book a flight", "play some music"]

    def fake_generate(input_ids=None, **_):
        rows = [long_row] if input_ids.size(0) == 1 else [long_row, short_row]
        return torch.tensor(rows)

    monkeypatch.setattr(model, "generate", fake_generate)
    kw = dict(as_numpy=False, max_input_len=16)
    _, alone = extract_embeddings(model, tok, texts[:1], **kw)
    _, batched = extract_embeddings(model, tok, texts, **kw)
    assert torch.allclose(alone[0], batched[0], atol=1e-5)
    with torch.no_grad():   # all five decoder positions of the long row, EOS included
        enc = tok(texts[:1], return_tensors="pt")
        hid = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                    decoder_input_ids=torch.tensor([long_row]),
                    output_hidden_states=True).decoder_hidden_states[-1][0]
    keep = [i for i, t in enumerate(long_row) if t != pad]
    assert torch.allclose(alone[0], hid[keep].mean(0), atol=1e-5)


@pytest.mark.parametrize("lora", [False, True])
def test_decoder_only_rollout_embedding_does_not_depend_on_left_padding(lora, tmp_path):
    from calib.rl.distance_trainer import _embed_from_ids

    model, tok = _load("decoder_only", tmp_path / "m")
    if lora:
        from peft import LoraConfig, TaskType, get_peft_model
        model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, r=2)).eval()
    tok.padding_side = "left"
    short = tok(["joke"], return_tensors="pt")
    both = tok(["joke", "what is my balance today"], padding=True, return_tensors="pt")
    cont = torch.tensor([[5, 6]])
    pad = tok.pad_token_id

    alone = _embed_from_ids(model, short["input_ids"], short["attention_mask"],
                            torch.cat([short["input_ids"], cont], 1), "decoder_only", pad,
                            short["input_ids"].size(1))
    padded = _embed_from_ids(model, both["input_ids"], both["attention_mask"],
                             torch.cat([both["input_ids"], cont.repeat(2, 1)], 1), "decoder_only",
                             pad, both["input_ids"].size(1))
    assert abs(alone[0] - padded[0]).max() < 1e-5


# --------------------------------------------------------------------------- #
# MC-Dropout baseline
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("arch", ["encoder_decoder", "bart", "decoder_only"])
def test_mc_dropout_passes_are_stochastic_and_leave_the_model_in_eval_mode(arch, tmp_path):
    from calib.baselines.detectors import mc_dropout_predictive_entropy

    model, tok = _load(arch, tmp_path / "m", dropout=0.5)
    enc = tok(["book a flight"], return_tensors="pt")
    torch.manual_seed(0)
    a = mc_dropout_predictive_entropy(model, enc["input_ids"], enc["attention_mask"], n_passes=1)
    torch.manual_seed(1)
    b = mc_dropout_predictive_entropy(model, enc["input_ids"], enc["attention_mask"], n_passes=1)
    assert abs(a[0] - b[0]) > 1e-6
    assert not model.training


def test_mc_dropout_scores_the_first_label_token_not_a_forced_bos(tmp_path):
    from calib.baselines.detectors import mc_dropout_predictive_entropy

    model, tok = _load("bart", tmp_path / "m")           # dropout 0: passes are deterministic
    enc = tok(["book a flight"], return_tensors="pt")
    got = mc_dropout_predictive_entropy(model, enc["input_ids"], enc["attention_mask"], n_passes=2)
    start, bos = model.config.decoder_start_token_id, model.generation_config.forced_bos_token_id
    assert bos is not None
    with torch.no_grad():
        logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                       decoder_input_ids=torch.tensor([[start, bos]])).logits[0, -1]
    p = torch.softmax(logits, -1)
    assert got[0] == pytest.approx(float(-(p * p.log()).sum()), abs=1e-5)


def test_mc_dropout_score_does_not_depend_on_left_padding(tmp_path):
    from calib.baselines.detectors import mc_dropout_predictive_entropy

    model, tok = _load("decoder_only", tmp_path / "m")   # dropout 0
    tok.padding_side = "left"
    short = tok(["joke"], return_tensors="pt")
    both = tok(["joke", "what is my balance today"], padding=True, return_tensors="pt")
    alone = mc_dropout_predictive_entropy(model, short["input_ids"], short["attention_mask"], n_passes=1)
    padded = mc_dropout_predictive_entropy(model, both["input_ids"], both["attention_mask"], n_passes=1)
    assert alone[0] == pytest.approx(padded[0], abs=1e-5)


# --------------------------------------------------------------------------- #
# smoke runs
# --------------------------------------------------------------------------- #
def test_a_smoke_run_neither_completes_nor_is_aggregated_as_the_real_run(tmp_path):
    import aggregate

    kw = dict(model="gpt2", dataset="clinc150", method="entropy_rl", seed=0)
    base = {"output_root": str(tmp_path)}
    smoke, real = config_for_run(base, smoke=True, **kw), config_for_run(base, **kw)
    assert smoke.run_dir != real.run_dir

    smoke.run_dir.mkdir(parents=True)
    (smoke.run_dir / "results.json").write_text(json.dumps({
        "model": "gpt2", "dataset": "clinc150", "method": "entropy_rl", "seed": 0,
        "config": {"smoke": True}, "ood": {"near": {"auroc": 0.9}}}))
    assert is_run_complete(smoke) and not is_run_complete(real)
    assert aggregate.load_rows(str(tmp_path)) == []


# --------------------------------------------------------------------------- #
# prompt tuning
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("family", ["encoder_decoder", "decoder_only"])
def test_prompt_tuned_run_reports_the_mahalanobis_baseline(family, tmp_path):
    from calib.eval import run_eval
    from calib.rl import run_entropy_rl

    sft = _save_tiny_checkpoint(family, tmp_path / "sft")
    cfg = _cfg(sft, tmp_path, "self_critical")
    cfg.ft_regime = cfg.peft.regime = "prompt"
    cfg.peft.num_virtual_tokens = 4
    cfg.exp_id = cfg.compute_exp_id()
    ckpt = run_entropy_rl(cfg, sft, bundle=_bundle())
    res = run_eval(cfg, checkpoint=ckpt, bundle=_bundle(), md_fit_size=12, mc_passes=0, write=False)
    assert "mahalanobis" in res["baselines"]


def test_teacher_forced_stats_read_the_label_positions_of_a_prompt_tuned_model(tmp_path):
    from peft import PromptTuningConfig, TaskType, get_peft_model
    from calib.eval import _teacher_forced_stats

    base, tok = _load("decoder_only", tmp_path / "m")
    torch.manual_seed(0)
    model = get_peft_model(base, PromptTuningConfig(task_type=TaskType.CAUSAL_LM, num_virtual_tokens=4)).eval()
    cfg = _cfg(str(tmp_path / "m"), tmp_path, "self_critical")
    _, _, first_logits, _ = _teacher_forced_stats(model, tok, ["book a flight"], [LABELS[0]], None,
                                                 "decoder_only", torch.device("cpu"), cfg)
    prompt = tok("book a flight")["input_ids"]
    label = tok(" " + LABELS[0], add_special_tokens=False)["input_ids"]
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([prompt + label])).logits[0]
    # 4 virtual tokens precede the prompt; the last prompt position predicts the label
    assert torch.allclose(torch.tensor(first_logits[0]), logits[4 + len(prompt) - 1], atol=1e-5)


def test_smoke_sweep_plans_its_own_run_directories(tmp_path):
    import subprocess

    def planned(*flags):
        out = subprocess.run([sys.executable, "run_sweep.py", "--tier", "configs/tier3_rlalgo.yaml",
                              "--dry-run", "--output-root", str(tmp_path), *flags],
                             capture_output=True, text=True, check=True,
                             cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).stdout
        return {os.path.basename(l.strip()) for l in out.splitlines() if "__" in l}

    real, smoke = planned(), planned("--smoke")
    assert len(real) == len(smoke) == 54
    assert smoke == {"smoke__" + r for r in real}


def test_prompt_tuned_embedding_pools_the_real_tokens_only(tmp_path):
    from peft import PromptTuningConfig, TaskType, get_peft_model
    from calib.models import extract_embeddings

    base, tok = _load("decoder_only", tmp_path / "m")
    torch.manual_seed(0)
    model = get_peft_model(base, PromptTuningConfig(task_type=TaskType.CAUSAL_LM, num_virtual_tokens=4)).eval()
    z_enc, z_dec = extract_embeddings(model, tok, ["book a flight"], targets=[LABELS[0]],
                                      as_numpy=False, max_input_len=16, max_target_len=4)
    prompt = tok("book a flight")["input_ids"]
    label = tok(" " + LABELS[0], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    with torch.no_grad():
        hid = model(input_ids=torch.tensor([prompt + label]), output_hidden_states=True).hidden_states[-1][0]
    assert hid.size(0) == 4 + len(prompt) + len(label)
    assert torch.allclose(z_enc[0], hid[4:4 + len(prompt)].mean(0), atol=1e-5)
    assert torch.allclose(z_dec[0], hid[4 + len(prompt):].mean(0), atol=1e-5)


def test_bart_temperature_fit_uses_the_first_label_token_not_the_constant_bos(tmp_path):
    from calib.eval import _teacher_forced_stats

    model, tok = _load("bart", tmp_path / "m")
    tok.add_special_tokens({"bos_token": "<s>"})
    bos = tok.bos_token_id
    real_call = tok.__class__.__call__

    def with_bos(self, *a, text_target=None, **kw):     # BART labels are <s> ... </s>
        out = real_call(self, *a, text_target=text_target, **kw)
        if text_target is not None:
            ids = out["input_ids"]
            out["input_ids"] = torch.cat([torch.full((ids.size(0), 1), bos), ids], dim=1)
        return out

    tok.__class__ = type("BosTok", (tok.__class__,), {"__call__": with_bos})
    cfg = _cfg(str(tmp_path / "m"), tmp_path, "self_critical")
    labels = LABELS[:3]
    _, _, _, first = _teacher_forced_stats(
        model, tok, ["book a flight", "play some music", "what is my balance"], labels,
        None, "encoder_decoder", torch.device("cpu"), cfg)
    assert first.tolist() == [tok.convert_tokens_to_ids(l) for l in labels]


# --------------------------------------------------------------------------- #
# the anchor (teacher-forced) and the roll-outs (generated) are embedded alike
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("arch", ["encoder_decoder", "bart", "decoder_only"])
def test_a_rollout_that_reproduces_the_label_gets_the_anchor_embedding(arch, tmp_path):
    """Batched with a longer prompt and followed by padding, as in the RL loop."""
    from calib.models import extract_embeddings
    from calib.rl.distance_trainer import _embed_from_ids

    model, tok = _load(arch, tmp_path / "m")
    family = "decoder_only" if arch == "decoder_only" else "encoder_decoder"
    if family == "decoder_only":
        tok.padding_side = "left"                    # pad == eos for this tokenizer
    pad, eos = tok.pad_token_id, tok.eos_token_id
    label = LABELS[0]
    ze, zd = extract_embeddings(model, tok, ["joke"], targets=[label], as_numpy=False,
                                max_input_len=16, max_target_len=4)
    anchor = torch.cat([ze, zd], dim=1)[0]

    enc = tok(["joke", "what is my balance today"], padding=True, return_tensors="pt")
    ids, attn = enc["input_ids"], enc["attention_mask"]
    lab = tok(text_target=[label], add_special_tokens=(family == "encoder_decoder"))["input_ids"][0]
    if family == "encoder_decoder":
        resp = [model.config.decoder_start_token_id] + lab + [pad, pad]        # ... </s> <pad> <pad>
        seqs = torch.tensor([resp, resp])
    else:
        resp = lab + [eos, pad, pad]
        seqs = torch.cat([ids, torch.tensor([resp, resp])], dim=1)
    z = _embed_from_ids(model, ids, attn, seqs, family, pad, ids.size(1), eos)
    assert abs(torch.tensor(z[0]) - anchor.double()).max().item() < 1e-5


def test_self_critical_scoring_equals_the_sampled_log_probs_on_a_padded_pad_eos_batch(tmp_path):
    from transformers import AutoTokenizer
    from calib.models import load_temp_value_model
    from calib.rl.entropy_trainer import _eos_mask, _seq_logprob_and_kl, banned_tokens

    p = _save_tiny_checkpoint("decoder_only", tmp_path / "m")
    tok = AutoTokenizer.from_pretrained(p)
    tok.padding_side, tok.pad_token = "left", tok.eos_token
    model, _ = load_temp_value_model(p, family="decoder_only")
    ref, _ = load_temp_value_model(p, family="decoder_only")
    model.eval(); ref.eval()
    torch.manual_seed(3)
    with torch.no_grad():                                   # a temperature head that is not neutral
        for q in model.temperature_head.parameters():
            q.add_(torch.randn_like(q))
    enc = tok(["joke", "what is my balance today"] * 3, padding=True, return_tensors="pt")
    ids, attn = enc["input_ids"], enc["attention_mask"]
    P = ids.size(1)
    torch.manual_seed(0)    # 30 steps x 6 rows over a 22-token vocabulary: EOS is all but certain
    out = model.generate(input_ids=ids, attention_mask=attn, do_sample=True, top_k=0, top_p=1.0,
                         max_new_tokens=30, min_new_tokens=1, pad_token_id=tok.pad_token_id,
                         output_scores=True, return_dict_in_generate=True)
    gen = out.sequences[:, P:]
    mask = _eos_mask(gen, tok.eos_token_id, gen.size(1), gen.device)
    sampled = torch.stack([torch.log_softmax(s.float(), -1) for s in out.scores], 1)
    sampled = sampled.gather(-1, gen.unsqueeze(-1)).squeeze(-1).masked_fill(mask == 0, 0.0)
    expected = sampled.sum(1) / mask.sum(1)

    model.train()                                           # the trainer may hand it over in any mode
    logp, _ = _seq_logprob_and_kl(model, ref, ids, attn, out.sequences, "decoder_only", P,
                                  tok.pad_token_id, eos_id=tok.eos_token_id,
                                  banned=banned_tokens(out.scores))
    assert (gen == tok.eos_token_id).any()                  # EOS is part of what is scored
    assert torch.allclose(logp, expected, atol=1e-4)


# --------------------------------------------------------------------------- #
# DARL threshold and acceptance rule
# --------------------------------------------------------------------------- #
def test_anchor_split_keeps_held_out_examples_for_the_threshold():
    from calib.rl.distance_trainer import _anchor_split

    assert _anchor_split(15000, 2000) == (2000, 500)
    assert _anchor_split(2300, 2000) == (2000, 300)
    assert _anchor_split(2050, 2000) == (1640, 410)         # too few left over: set a fifth aside
    assert _anchor_split(12, 2000) == (10, 2)


def test_distance_threshold_is_the_quantile_over_held_out_embeddings():
    import numpy as np
    from calib.rl.gmm import DualGMM

    rng = np.random.default_rng(0)
    fit, held = rng.normal(size=(60, 40)), rng.normal(size=(200, 40))
    g = DualGMM(n_components=2, seed=0).init_anchor(fit, tau_quantile=0.95, Z_held_out=held)
    assert g.tau_d == pytest.approx(float(np.quantile(g.anchor.d_min(held), 0.95)))
    in_sample = float(np.quantile(g.anchor.d_min(fit), 0.95))
    assert g.tau_d > 2 * in_sample              # 60 points in 40 dimensions: in-sample is far too small
    assert DualGMM(n_components=2, seed=0).init_anchor(fit).tau_d == pytest.approx(in_sample)


def test_id_rollouts_are_accepted_against_the_running_mean_of_id_rewards():
    import numpy as np
    from calib.rl.distance_trainer import _accept_id_rollouts

    is_id = np.array([True, True, True, False, False])
    rewards = np.array([-1.0, 0.0, 0.5, 3.0, 3.0])          # OOD rewards are on another scale
    acc, mean = _accept_id_rollouts(rewards, is_id, None)
    assert mean == pytest.approx(-1 / 6)                    # starts from the first batch, ID only
    assert acc.tolist() == [False, True, True, False, False]
    acc, mean = _accept_id_rollouts(rewards + 1.0, is_id, mean)
    assert mean == pytest.approx(0.99 * (-1 / 6) + 0.01 * (5 / 6))
    assert acc.tolist() == [True, True, True, False, False]
    acc, mean = _accept_id_rollouts(np.array([3.0]), np.array([False]), None)
    assert not acc.any() and mean is None


# --------------------------------------------------------------------------- #
# token-level calibration statistics of a calibrated model
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("family", ["encoder_decoder", "decoder_only"])
def test_teacher_forced_stats_carry_the_temperature_of_a_calibrated_model(family, tmp_path):
    from transformers import AutoTokenizer
    from calib.eval import _teacher_forced_stats
    from calib.models import load_temp_value_model

    p = _save_tiny_checkpoint(family, tmp_path / "m")
    tok = AutoTokenizer.from_pretrained(p)
    if family == "decoder_only":
        tok.pad_token = tok.eos_token
    model, _ = load_temp_value_model(p, family=family)
    model.eval()
    torch.manual_seed(0)
    with torch.no_grad():
        for q in model.temperature_head.parameters():
            q.add_(torch.randn_like(q))
    cfg = _cfg(p, tmp_path, "self_critical")
    args = (tok, ["book a flight"], [LABELS[0]], None, family, torch.device("cpu"), cfg)
    _, _, scaled, _ = _teacher_forced_stats(model, *args)
    _, _, plain, _ = _teacher_forced_stats(model.pretrained_model, *args)

    enc = tok(["book a flight"], return_tensors="pt")
    with torch.no_grad():   # tau is a function of the prompt alone
        tau = model._predict_tau(enc["input_ids"], enc["attention_mask"]).item()
    assert abs(tau - 1.0) > 0.05
    assert torch.allclose(torch.tensor(scaled), torch.tensor(plain) / tau, atol=1e-4)


# --------------------------------------------------------------------------- #
# fine-tuning cache and label truncation
# --------------------------------------------------------------------------- #
def test_cached_checkpoint_fine_tuned_with_other_settings_is_refused(tmp_path):
    from calib.train import run_sft

    base = _save_tiny_checkpoint("encoder_decoder", tmp_path / "base")
    cfg = _cfg(base, tmp_path, "self_critical")
    cfg.sft_cache_root = str(tmp_path / "sft_cache")
    path = run_sft(cfg, bundle=_bundle())
    assert run_sft(cfg, bundle=_bundle()) == path          # same settings: cache hit
    cfg.max_target_len = 8
    with pytest.raises(RuntimeError, match="max_target_len"):
        run_sft(cfg, bundle=_bundle())

    meta_file = os.path.join(path, "sft_meta.json")         # a checkpoint from before the
    meta = json.load(open(meta_file))                       # settings were recorded is kept
    json.dump({k: v for k, v in meta.items() if k != "max_target_len"}, open(meta_file, "w"))
    assert run_sft(cfg, bundle=_bundle()) == path


@pytest.mark.parametrize("family", ["encoder_decoder", "decoder_only"])
def test_labels_longer_than_the_target_budget_are_reported(family, tmp_path):
    from transformers import AutoTokenizer
    from calib.train.sft import truncated_labels

    tok = AutoTokenizer.from_pretrained(_save_tiny_checkpoint(family, tmp_path / "m"))
    long = " ".join(LABELS[:3])
    assert truncated_labels(tok, [LABELS[0], long, long], 2, family) == [long]
    assert truncated_labels(tok, [LABELS[0], long], 4, family) == []


def test_reference_log_prob_scores_each_label_token_at_its_own_position(tmp_path):
    from calib.rl.rewards import average_logprob_of_reference

    model, tok = _load("encoder_decoder", tmp_path / "m")
    enc = tok(["book a flight"], return_tensors="pt")
    got = average_logprob_of_reference(model, tok, enc["input_ids"], enc["attention_mask"],
                                       [LABELS[0]], "encoder_decoder", max_target_len=4)
    lab = tok(text_target=[LABELS[0]], return_tensors="pt")["input_ids"]      # label </s>
    start = torch.tensor([[model.config.decoder_start_token_id]])
    with torch.no_grad():
        logp = torch.log_softmax(model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                                       decoder_input_ids=torch.cat([start, lab[:, :-1]], 1)).logits, -1)
    want = logp[0, torch.arange(lab.size(1)), lab[0]].mean()
    assert got[0].item() == pytest.approx(want.item(), abs=1e-5)


# --------------------------------------------------------------------------- #
# temperature pooling
# --------------------------------------------------------------------------- #
def _calibrated(wrapper, path):
    """Tiny decoder-only model behind one of the two temperature-head wrappers, head perturbed."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from calib.models import load_temp_value_model
    from calib.models.plain_wrapper import TempHeadModel

    p = _save_tiny_checkpoint("decoder_only", path)
    tok = AutoTokenizer.from_pretrained(p)
    tok.padding_side, tok.pad_token = "left", tok.eos_token
    if wrapper == "plain":
        model = TempHeadModel(AutoModelForCausalLM.from_pretrained(p), "decoder_only")
    else:
        model, _ = load_temp_value_model(p, family="decoder_only")
    torch.manual_seed(0)
    with torch.no_grad():
        for q in model.temperature_head.parameters():
            q.add_(torch.randn_like(q))
    return model.eval(), tok


@pytest.mark.parametrize("wrapper", ["value_head", "plain"])
def test_temperature_does_not_depend_on_left_padding(wrapper, tmp_path):
    model, tok = _calibrated(wrapper, tmp_path / "m")
    short = tok(["joke"], return_tensors="pt")
    both = tok(["joke", "what is my balance today"], padding=True, return_tensors="pt")
    with torch.no_grad():
        alone = model._predict_tau(short["input_ids"], short["attention_mask"])[0].item()
        padded = model._predict_tau(both["input_ids"], both["attention_mask"])[0].item()
    assert alone == pytest.approx(padded, abs=1e-5)


@pytest.mark.parametrize("wrapper", ["value_head", "plain"])
def test_temperature_is_a_function_of_the_prompt_while_scoring(wrapper, tmp_path):
    model, tok = _calibrated(wrapper, tmp_path / "m")
    prompt = tok(["book a flight"], return_tensors="pt")["input_ids"]
    full = torch.cat([prompt, torch.tensor([[5, 6, 7]])], dim=1)
    with torch.no_grad():
        want = model._predict_tau(prompt, torch.ones_like(prompt)).item()
        model.set_tau_prompt_lengths(torch.tensor([prompt.size(1)]))
        got = model._predict_tau(full, torch.ones_like(full)).item()
        model.set_tau_prompt_lengths(None)
        unscoped = model._predict_tau(full, torch.ones_like(full)).item()
    assert got == pytest.approx(want, abs=1e-5)
    assert abs(unscoped - want) > 1e-4


# --------------------------------------------------------------------------- #
# what the training loops hand to the pieces tested above
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("method", ["entropy_rl", "distance_rl"])
def test_training_loop_scores_what_it_sampled_without_dropout(method, tmp_path, monkeypatch):
    import calib.rl.distance_trainer as dt
    import calib.rl.entropy_trainer as et
    from calib.rl import run_distance_rl, run_entropy_rl

    seen = []
    real = et._seq_logprob_and_kl

    def spy(model, ref_model, *a, eos_id=None, banned=None, **kw):
        seen.append((model.training, eos_id, banned))
        return real(model, ref_model, *a, eos_id=eos_id, banned=banned, **kw)

    monkeypatch.setattr(et, "_seq_logprob_and_kl", spy)
    monkeypatch.setattr(dt, "_seq_logprob_and_kl", spy)
    sft = _save_tiny_checkpoint("decoder_only", tmp_path / "sft")
    cfg = _cfg(sft, tmp_path, "self_critical")
    cfg.method, cfg.distance.n_components = method, 2
    cfg.exp_id = cfg.compute_exp_id()
    if method == "entropy_rl":
        run_entropy_rl(cfg, sft, bundle=_bundle())
    else:
        run_distance_rl(cfg, sft, bundle=_bundle(), combined=False)

    assert seen
    for training, eos_id, banned in seen:
        assert not training                                  # sampled and scored in eval mode
        assert eos_id is not None
        assert banned and 0 in banned and banned[0].shape[0] <= cfg.train.mini_batch_size


def test_distance_trainer_uses_a_held_out_threshold_and_honours_a_configured_one(tmp_path, monkeypatch):
    import calib.rl.distance_trainer as dt
    from calib.rl.gmm import DualGMM

    held, thresholds = [], []
    real_init, real_reward = DualGMM.init_anchor, dt._distance_reward

    def init_spy(self, Z, tau_quantile=0.95, Z_held_out=None):
        held.append((len(Z), 0 if Z_held_out is None else len(Z_held_out)))
        return real_init(self, Z, tau_quantile=tau_quantile, Z_held_out=Z_held_out)

    def reward_spy(d_min, H, q, is_ood, cfg, combined, tau_d):
        thresholds.append(tau_d)
        return real_reward(d_min, H, q, is_ood, cfg, combined, tau_d)

    monkeypatch.setattr(DualGMM, "init_anchor", init_spy)
    monkeypatch.setattr(dt, "_distance_reward", reward_spy)
    sft = _save_tiny_checkpoint("encoder_decoder", tmp_path / "sft")
    for configured in (0.0, 7.0):
        cfg = _cfg(sft, tmp_path, "self_critical")
        cfg.method, cfg.distance.n_components, cfg.distance.tau_d = "distance_rl", 2, configured
        cfg.exp_id = cfg.compute_exp_id()
        held.clear(); thresholds.clear()
        dt.run_distance_rl(cfg, sft, bundle=_bundle(), combined=False,
                           out_dir=str(tmp_path / f"rl{configured}"))
        assert held == [(10, 2)]                             # 12 ID rows: 10 fit, 2 held out
        if configured:
            assert set(thresholds) == {7.0}
        else:
            assert len(set(thresholds)) == 1 and thresholds[0] > 0


def test_aggregate_skips_a_distance_run_that_fell_back_to_another_score(tmp_path):
    import aggregate

    def write(name, primary):
        d = tmp_path / name
        d.mkdir()
        (d / "results.json").write_text(json.dumps({
            "model": "gpt2", "dataset": "clinc150", "method": "distance_rl", "seed": 0,
            "ood_primary_score": primary, "ood": {"auroc": 0.9}}))

    write("ok", "darl_dmin")
    write("fell_back", "mahalanobis")
    rows = aggregate.load_rows(str(tmp_path))
    assert [r["method"] for r in rows] == ["distance_rl"] and rows[0]["near"] == 0.9


def test_reference_label_that_fills_the_budget_gets_no_eos(tmp_path):
    """Generation stops after max_target_len tokens, so such a label never ends in EOS."""
    from calib.models import extract_embeddings

    model, tok = _load("decoder_only", tmp_path / "m")
    prompt = tok("book a flight")["input_ids"]
    two = " ".join(LABELS[:2])
    ids = tok(" " + two, add_special_tokens=False)["input_ids"]
    assert len(ids) == 2
    for budget, cont in ((2, ids), (3, ids + [tok.eos_token_id])):
        _, z = extract_embeddings(model, tok, ["book a flight"], targets=[two], as_numpy=False,
                                  max_input_len=16, max_target_len=budget)
        with torch.no_grad():
            hid = model(input_ids=torch.tensor([prompt + cont]), output_hidden_states=True).hidden_states[-1][0]
        assert torch.allclose(z[0], hid[len(prompt):].mean(0), atol=1e-5)


def test_evaluation_hands_the_calibrated_model_to_the_token_level_statistics(tmp_path, monkeypatch):
    import calib.eval as ev
    from calib.rl import run_entropy_rl

    got = []
    real = ev._teacher_forced_stats
    monkeypatch.setattr(ev, "_teacher_forced_stats",
                        lambda model, *a, **kw: (got.append(model), real(model, *a, **kw))[1])
    sft = _save_tiny_checkpoint("encoder_decoder", tmp_path / "sft")
    cfg = _cfg(sft, tmp_path, "self_critical")
    ckpt = run_entropy_rl(cfg, sft, bundle=_bundle())
    ev.run_eval(cfg, checkpoint=ckpt, bundle=_bundle(), md_fit_size=12, mc_passes=0, write=False)
    assert len(got) == 1 and hasattr(got[0], "temperature_head")
