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
        return _seq_logprob_and_kl(model, ref, ids, attn, seqs, family, ids.size(1), tok.pad_token_id)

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
    label = tok(" " + LABELS[0], add_special_tokens=False)["input_ids"]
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
