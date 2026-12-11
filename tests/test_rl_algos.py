"""Entropy-RL estimators: advantage / objective arithmetic and an end-to-end training
step on tiny randomly initialised models (CPU, offline, a few seconds).

  pytest tests/test_rl_algos.py
"""

import json
import math
import os
import sys

import pytest
import torch
from datasets import Dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from calib.config import load_config  # noqa: E402
from calib.data import TaskBundle  # noqa: E402
from calib.rl import run_entropy_rl  # noqa: E402
from calib.rl.entropy_trainer import (  # noqa: E402
    _token_logps, banned_tokens, clipped_surrogate, group_relative_advantage,
    kl_shaped_advantage, reference_kl,
)

LABELS = ["alpha", "beta", "gamma"]
WORDS = ["book", "a", "flight", "play", "some", "music", "what", "is", "my", "balance",
         "tell", "me", "joke", "weather", "today", "TASK_INTENT_CLASSIFICATION"] + LABELS


# --------------------------------------------------------------------------- #
# arithmetic
# --------------------------------------------------------------------------- #
def test_group_relative_advantage_is_the_per_prompt_z_score():
    adv = group_relative_advantage(torch.tensor([1.0, 2.0, 3.0, 5.0, 5.0, 5.0]), group_size=3)
    assert adv.tolist() == pytest.approx([-1.224743, 0.0, 1.224743, 0.0, 0.0, 0.0], abs=1e-4)


def test_kl_shaped_advantage_is_the_batch_normalised_return_to_go():
    rewards = torch.tensor([1.0, 0.0])
    logp_old = torch.tensor([[-1.0, -1.0], [-2.0, -9.0]])
    logp_ref = torch.tensor([[-1.5, -1.5], [-2.0, -3.0]])
    mask = torch.tensor([[1.0, 1.0], [1.0, 0.0]])
    adv = kl_shaped_advantage(rewards, logp_old, logp_ref, mask, kl_coef=0.2)
    # returns-to-go: [0.8, 0.9] and [0.0, pad]; z-scored over the three real tokens
    assert adv.flatten().tolist() == pytest.approx([0.57932, 0.82760, -1.40692, 0.0], abs=1e-4)


def test_clipped_surrogate_caps_gains_but_not_losses():
    logp_old = torch.zeros(2, 1)
    logp = torch.full((2, 1), math.log(1.5))
    mask = torch.ones(2, 1)
    loss = clipped_surrogate(logp, logp_old, torch.tensor([1.0, -1.0]), mask, clip_range=0.2)
    assert loss.tolist() == pytest.approx([-1.2, 1.5], abs=1e-5)


def test_clipped_surrogate_ignores_padding_tokens():
    logp_old = torch.zeros(1, 2)
    logp = torch.tensor([[0.0, 5.0]])
    loss = clipped_surrogate(logp, logp_old, torch.tensor([2.0]), torch.tensor([[1.0, 0.0]]), 0.2)
    assert loss.tolist() == pytest.approx([-2.0])


def test_reference_kl_is_zero_at_the_reference_and_positive_away_from_it():
    mask = torch.ones(1, 1)
    logp = torch.tensor([[-1.0]])
    assert reference_kl(logp, logp, mask).item() == pytest.approx(0.0)
    assert reference_kl(logp, logp + math.log(2.0), mask).item() == pytest.approx(0.306853, abs=1e-5)
    assert reference_kl(logp, logp - math.log(2.0), mask).item() == pytest.approx(0.193147, abs=1e-5)


# --------------------------------------------------------------------------- #
# end to end on tiny models
# --------------------------------------------------------------------------- #
def _tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    vocab = {"<pad>": 0, "</s>": 1, "<unk>": 2}
    for w in WORDS:
        vocab[w] = len(vocab)
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", eos_token="</s>",
                                   unk_token="<unk>"), len(vocab)


def _save_tiny_checkpoint(family, path):
    """A randomly initialised 2-layer model standing in for an SFT checkpoint."""
    from transformers import (
        BartConfig, BartForConditionalGeneration, GPT2Config, GPT2LMHeadModel, T5Config,
        T5ForConditionalGeneration,
    )

    tok, n_vocab = _tokenizer()
    torch.manual_seed(0)
    if family == "bart":  # decoder starts from EOS; BOS is forced first, EOS at the length limit
        tok.add_special_tokens({"bos_token": "<s>"})
        bos = tok.bos_token_id
        model = BartForConditionalGeneration(BartConfig(
            vocab_size=len(tok), d_model=32, encoder_layers=2, decoder_layers=2,
            encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=64,
            decoder_ffn_dim=64, max_position_embeddings=64, pad_token_id=0, eos_token_id=1,
            bos_token_id=bos, decoder_start_token_id=1, forced_bos_token_id=bos,
            forced_eos_token_id=1))
    elif family == "encoder_decoder":
        model = T5ForConditionalGeneration(T5Config(
            vocab_size=n_vocab, d_model=32, d_kv=8, d_ff=64, num_layers=2, num_heads=2,
            pad_token_id=0, eos_token_id=1, decoder_start_token_id=0))
    else:
        model = GPT2LMHeadModel(GPT2Config(
            vocab_size=n_vocab, n_positions=64, n_embd=32, n_layer=2, n_head=2,
            bos_token_id=1, eos_token_id=1, pad_token_id=0))
    model.save_pretrained(path)
    tok.save_pretrained(path)
    return str(path)


def _bundle():
    id_texts = ["book a flight", "play some music", "what is my balance"]
    rows_id = [{"text": id_texts[i % 3], "target": LABELS[i % 3], "label": i % 3, "is_ood": False}
               for i in range(12)]
    rows_ood = [{"text": "tell me a joke" if i % 2 else "weather today", "target": "oos",
                 "label": -1, "is_ood": True} for i in range(12)]
    id_ds, ood_ds = Dataset.from_list(rows_id), Dataset.from_list(rows_ood)
    return TaskBundle(name="toy", id_train=id_ds, id_test=id_ds, ood_train=ood_ds,
                      near_ood_test=ood_ds, far_ood_test=ood_ds, label_names=LABELS)


def _cfg(sft_path, tmp_path, algo):
    return load_config(overrides={
        "model": sft_path, "dataset": "clinc150", "method": "entropy_rl", "seed": 0,
        "smoke": True, "smoke_rl_steps": 3, "max_input_len": 16, "max_target_len": 4,
        "cache_dir": str(tmp_path / "cache"), "output_root": str(tmp_path / "runs"),
        "train.rl_algo": algo, "train.batch_size": 8, "train.mini_batch_size": 4,
        "train.group_size": 3, "train.ppo_epochs": 2, "train.warmup_head_steps": 1,
        "train.lr": 1e-2, "train.backbone_lr_scale": 1.0,
    })


@pytest.mark.parametrize("family", ["encoder_decoder", "decoder_only"])
@pytest.mark.parametrize("algo", ["self_critical", "grpo", "reinforce_pp"])
def test_training_updates_the_policy_and_saves_a_loadable_checkpoint(family, algo, tmp_path):
    from calib.models import load_temp_value_model

    sft_path = _save_tiny_checkpoint(family, tmp_path / "sft")
    cfg = _cfg(sft_path, tmp_path, algo)
    torch.manual_seed(0)
    out_dir = run_entropy_rl(cfg, sft_path, bundle=_bundle(), out_dir=str(tmp_path / "rl"))

    with open(os.path.join(out_dir, "rl_meta.json")) as f:
        meta = json.load(f)
    assert (meta["rl_algo"], meta["steps"], meta["family"]) == (algo, 3, family)
    assert meta["group_size"] == (3 if algo == "grpo" else 1)

    before, _ = load_temp_value_model(sft_path, family=family)
    after, _ = load_temp_value_model(out_dir, family=family)

    def moved(part):
        old, new = getattr(before, part).state_dict(), getattr(after, part).state_dict()
        assert all(torch.isfinite(v).all() for v in new.values() if v.is_floating_point())
        return any(not torch.equal(old[k], new[k]) for k in new)

    head_moved, backbone_moved = moved("temperature_head"), moved("pretrained_model")
    assert head_moved and backbone_moved


@pytest.mark.parametrize("algo", ["self_critical", "grpo", "reinforce_pp"])
def test_head_learns_a_higher_temperature_for_ood_than_for_id_inputs(algo, tmp_path):
    """With an entropy-only reward (low entropy on ID, high on OOD) and only the
    temperature head trainable, every estimator must separate the two input types.
    reinforce_pp has no per-prompt baseline (only the batch mean), so its gradient is
    much noisier and it gets more steps."""
    from transformers import AutoTokenizer
    from calib.models import load_temp_value_model

    sft_path = _save_tiny_checkpoint("encoder_decoder", tmp_path / "sft")
    cfg = _cfg(sft_path, tmp_path, algo)
    cfg.smoke, cfg.seed, cfg.train.rl_epochs = False, 2, 120 if algo == "reinforce_pp" else 10
    cfg.train.warmup_head_steps = 10 ** 6
    cfg.entropy.lambda_q, cfg.entropy.lambda_c, cfg.entropy.lambda_e = 0.0, 1.0, 1.0
    torch.manual_seed(2)
    out_dir = run_entropy_rl(cfg, sft_path, bundle=_bundle(), out_dir=str(tmp_path / "rl"))

    model, _ = load_temp_value_model(out_dir, family="encoder_decoder")
    model.eval()
    tok = AutoTokenizer.from_pretrained(out_dir)

    def mean_tau(texts):
        enc = tok([f"{cfg.task_token} {t}" for t in texts], padding=True, return_tensors="pt")
        with torch.no_grad():
            return model._predict_tau(enc["input_ids"], enc["attention_mask"]).mean().item()

    tau_id = mean_tau(["book a flight", "play some music", "what is my balance"])
    tau_ood = mean_tau(["tell me a joke", "weather today"])
    assert tau_ood > tau_id + 0.1


@pytest.mark.parametrize("arch", ["encoder_decoder", "decoder_only", "bart"])
def test_scored_log_probs_equal_the_distribution_generate_sampled_from(arch, tmp_path):
    """grpo / reinforce_pp importance ratios are taken against these log-probs, so they
    must match generation: unequal prompt lengths (padding), a temperature head that
    is no longer neutral, EOS barred at the first step, forced tokens (BART), and
    pad == eos for the decoder-only tokenizer."""
    family = "decoder_only" if arch == "decoder_only" else "encoder_decoder"
    from transformers import AutoTokenizer
    from calib.models import load_temp_value_model
    from calib.rl.entropy_trainer import _eos_mask

    sft_path = _save_tiny_checkpoint(arch, tmp_path / "sft")
    tok = AutoTokenizer.from_pretrained(sft_path)
    if family == "decoder_only":
        tok.padding_side = "left"
        tok.pad_token = tok.eos_token
    model, _ = load_temp_value_model(sft_path, family=family)
    ref, _ = load_temp_value_model(sft_path, family=family)
    model.eval(); ref.eval()
    torch.manual_seed(1)
    with torch.no_grad():
        for p in model.temperature_head.parameters():
            p.add_(torch.randn_like(p))

    enc = tok(["book a flight", "play some music today what is my balance", "joke"] * 4,
              padding=True, return_tensors="pt")
    ids, attn = enc["input_ids"], enc["attention_mask"]
    P = ids.size(1)
    out = model.generate(input_ids=ids, attention_mask=attn, do_sample=True, top_k=0, top_p=1.0,
                         max_new_tokens=5, min_new_tokens=1, pad_token_id=tok.pad_token_id,
                         output_scores=True, return_dict_in_generate=True)
    T = len(out.scores)
    gen = out.sequences[:, 1:1 + T] if family == "encoder_decoder" else out.sequences[:, P:P + T]
    sampled = torch.stack([torch.log_softmax(s.float(), -1) for s in out.scores], dim=1)
    sampled = sampled.gather(-1, gen.unsqueeze(-1)).squeeze(-1)

    if family == "decoder_only":
        model.set_tau_prompt_lengths(torch.full((ids.size(0),), P))
    with torch.no_grad():
        logp, _, mask = _token_logps(model, ref, ids, attn, out.sequences, family, P,
                                     tok.pad_token_id, eos_id=tok.eos_token_id, as_sampled=True,
                                     banned=banned_tokens(out.scores))

    assert torch.equal(mask, _eos_mask(gen, tok.eos_token_id, T, gen.device))
    assert mask.sum().item() > ids.size(0)          # more than one real token per row on average
    assert torch.isfinite(logp).all()               # padding after EOS never yields -inf / nan
    assert (logp - sampled).abs()[mask.bool()].max().item() < 1e-4


# --------------------------------------------------------------------------- #
# whole pipeline on tiny models: fine-tune -> calibrate -> evaluate
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("family", ["encoder_decoder", "decoder_only"])
@pytest.mark.parametrize("method", ["entropy_rl", "distance_rl"])
def test_fine_tune_then_calibrate_then_evaluate(family, method, tmp_path):
    from calib.eval import run_eval
    from calib.rl import run_distance_rl
    from calib.train import run_sft

    base = _save_tiny_checkpoint(family, tmp_path / "base")
    cfg = _cfg(base, tmp_path, "self_critical")
    cfg.method, cfg.sft_cache_root = method, str(tmp_path / "sft_cache")
    cfg.distance.n_components = 2
    cfg.exp_id = cfg.compute_exp_id()
    bundle = _bundle()

    sft_path = run_sft(cfg, bundle=bundle)
    assert run_sft(cfg, bundle=bundle) == sft_path          # second call is a cache hit
    if method == "entropy_rl":
        ckpt = run_entropy_rl(cfg, sft_path, bundle=bundle)
    else:
        ckpt = run_distance_rl(cfg, sft_path, bundle=bundle, combined=False)
    res = run_eval(cfg, checkpoint=ckpt, bundle=bundle, md_fit_size=12, mc_passes=0, write=True)

    assert res["ood_primary_score"] == ("entropy" if method == "entropy_rl" else "darl_dmin")
    assert 0.5 <= res["ood"]["auroc"] <= 1.0
    assert 0.0 <= res["quality"]["accuracy"] <= 1.0
    assert {"msp_ood", "energy", "mahalanobis"} <= set(res["baselines"])
    with open(os.path.join(cfg.output_root, cfg.exp_id, "results.json")) as f:
        assert json.load(f)["exp_id"] == cfg.exp_id


# --------------------------------------------------------------------------- #
# decoder-only labels are tokenised the way fine-tuning tokenised them
# --------------------------------------------------------------------------- #
def _space_sensitive_gpt2(path):
    """Tiny GPT-2 whose tokenizer, like byte-level BPE, gives "x" and " x" different ids."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    vocab = {"<pad>": 0, "</s>": 1, "<unk>": 2}
    for w in WORDS:
        vocab[w] = len(vocab)
        vocab["\u0120" + w] = len(vocab)          # the form that follows a space
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", eos_token="</s>",
                                  unk_token="<unk>")
    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=len(vocab), n_positions=64, n_embd=32,
                                       n_layer=2, n_head=2, bos_token_id=1, eos_token_id=1,
                                       pad_token_id=0))
    model.save_pretrained(path); tok.save_pretrained(path)
    return model.eval(), tok, vocab


def test_reference_embedding_reads_the_label_tokens_fine_tuning_used(tmp_path):
    from calib.models import extract_embeddings

    model, tok, vocab = _space_sensitive_gpt2(tmp_path / "m")
    label = LABELS[0]
    spaced, bare = vocab["\u0120" + label], vocab[label]
    assert spaced != bare
    prompt = tok("book a flight")["input_ids"]

    _, z_dec = extract_embeddings(model, tok, ["book a flight"], targets=[label],
                                  max_input_len=16, max_target_len=4, as_numpy=False)
    with torch.no_grad():   # the label as fine-tuning wrote it: " label" then EOS
        hidden = model(input_ids=torch.tensor([prompt + [spaced, tok.eos_token_id]]),
                       output_hidden_states=True).hidden_states[-1]
    assert torch.allclose(z_dec[0], hidden[0, -2:].mean(0), atol=1e-5)


def test_teacher_forced_calibration_uses_the_label_tokens_fine_tuning_used(tmp_path):
    from calib.eval import _teacher_forced_stats

    model, tok, vocab = _space_sensitive_gpt2(tmp_path / "m")
    cfg = _cfg(str(tmp_path / "m"), tmp_path, "self_critical")
    labels = LABELS[:3]
    _, _, _, first = _teacher_forced_stats(
        model, tok, ["book a flight", "play some music", "what is my balance"], labels,
        None, "decoder_only", torch.device("cpu"), cfg)
    assert first.tolist() == [vocab["\u0120" + l] for l in labels]


def test_teacher_forced_calibration_counts_the_eos_token(tmp_path):
    from calib.eval import _teacher_forced_stats

    model, tok, _ = _space_sensitive_gpt2(tmp_path / "m")
    cfg = _cfg(str(tmp_path / "m"), tmp_path, "self_critical")
    conf, correct, _, _ = _teacher_forced_stats(model, tok, ["book a flight"], [LABELS[0]], None,
                                               "decoder_only", torch.device("cpu"), cfg)
    assert len(conf) == len(correct) == 2          # one label token + EOS
