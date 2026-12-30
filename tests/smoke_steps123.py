"""Smoke test for steps 1-3: config infra, data layer, model wrappers + embeddings.

Runs on a 50-example CLINC150 subset on a single GPU. Verifies:
  1. config: load+override, seeding, init_run freezes config/env, results roundtrip.
  2. data:   canonical columns, ID vs near/far OOD is_ood flags, length stats.
  3. models: BART (encoder-decoder) AND gpt2 (decoder-only) wrappers predict tau,
             forward()/generate() run with tau-scaling, extract_embeddings returns
             finite (z_enc, z_dec).

Usage:
  CUDA_VISIBLE_DEVICES=0 python tests/smoke_steps123.py
"""

import os
import sys

import numpy as np
import torch

# repo root on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoTokenizer

from calib.config import (
    ExperimentConfig, load_config, init_run, set_global_seed,
    empty_results, write_results, is_run_complete,
)
from calib.data import load_bundle, report_length_stats, CANONICAL_COLUMNS
from calib.models import load_temp_value_model, extract_embeddings

CACHE = os.environ.get("CALIB_CACHE_DIR", "cache_dir")
os.makedirs(CACHE, exist_ok=True)


def ok(msg):
    print(f"  [OK] {msg}")


def section(msg):
    print(f"\n=== {msg} ===")


def test_config():
    section("STEP 1: config + reproducibility")
    set_global_seed(0)
    cfg = load_config(overrides={
        "model": "facebook/bart-base", "dataset": "clinc150",
        "method": "entropy_rl", "ft_regime": "full", "seed": 0,
        "smoke": True, "output_root": "runs_smoke_config", "cache_dir": CACHE,
        "train.lr": 2e-5, "entropy.lambda_c": 0.3,
    })
    assert cfg.exp_id == "smoke__bart-base__clinc150__entropy_rl__full__s0", cfg.exp_id
    assert abs(cfg.train.lr - 2e-5) < 1e-12 and abs(cfg.entropy.lambda_c - 0.3) < 1e-12
    ok(f"config resolved: exp_id={cfg.exp_id}, lr={cfg.train.lr}, lambda_c={cfg.entropy.lambda_c}")
    run_dir = init_run(cfg)
    assert (run_dir / "config.json").exists() and (run_dir / "env.json").exists()
    res = empty_results(cfg)
    res["ood"]["auroc"] = 0.5  # placeholder ONLY for the roundtrip test
    write_results(run_dir, res)
    assert is_run_complete(cfg)
    ok(f"run dir frozen + results.json roundtrip at {run_dir}")
    # reject unknown keys loudly
    try:
        load_config(overrides={"not_a_key": 1})
        raise AssertionError("should have rejected unknown key")
    except KeyError:
        ok("unknown config keys rejected loudly")
    return cfg


def test_data():
    section("STEP 2: data layer (clinc150)")
    b = load_bundle("clinc150", cache_dir=CACHE, seed=0, smoke=True, smoke_size=50)
    print("  bundle summary:", b.summary())
    for name in ["id_train", "id_test", "ood_train", "near_ood_test", "far_ood_test"]:
        ds = getattr(b, name)
        assert ds is not None and len(ds) > 0, f"{name} empty"
        assert set(CANONICAL_COLUMNS).issubset(ds.column_names), ds.column_names
    assert all(v is False for v in b.id_train["is_ood"]), "ID train leaked OOD"
    assert all(v is True for v in b.near_ood_test["is_ood"]), "near-OOD not flagged"
    assert all(v is True for v in b.far_ood_test["is_ood"]), "far-OOD not flagged"
    assert b.near_ood_test["target"][0] == "oos"
    ok(f"canonical splits + is_ood flags correct; {len(b.label_names)} ID labels")
    stats = report_length_stats(b)  # whitespace fallback (no tokenizer)
    print("  length stats (words):", {k: v["median"] for k, v in stats["splits"].items()})
    assert stats["splits"]["id_test"]["median"] < 40, "ID text not short?"
    ok("length stats computed (short-text premise holds)")
    return b


def _exercise_model(model_id, family_hint, bundle):
    tok = AutoTokenizer.from_pretrained(model_id, cache_dir=CACHE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model, family = load_temp_value_model(model_id, family="auto", tau_min=0.5, tau_max=2.5)
    assert family == family_hint, f"{model_id}: detected {family}, expected {family_hint}"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    texts = [f"{ '' } {t}".strip() for t in bundle.id_test["text"][:8]]
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)

    # tau prediction
    tau = model._predict_tau(enc["input_ids"], enc["attention_mask"])
    assert tau.shape[0] == len(texts)
    assert torch.all(tau >= 0.5 - 1e-4) and torch.all(tau <= 2.5 + 1e-4), tau
    ok(f"{model_id}: tau in [{tau.min():.3f}, {tau.max():.3f}] ({family})")

    # forward with tau-scaling
    with torch.no_grad():
        if family == "encoder_decoder":
            dec_start = model.pretrained_model.config.decoder_start_token_id
            dec_in = torch.full((len(texts), 1), dec_start, device=device)
            out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                        decoder_input_ids=dec_in)
        else:
            out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
    logits = out[0] if isinstance(out, tuple) else out.logits
    assert torch.isfinite(logits).all(), "non-finite logits after tau scaling"
    ok(f"{model_id}: forward() tau-scaled logits finite, shape={tuple(logits.shape)}")

    # generate with per-sample temperature
    gen = model.generate(
        input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
        max_new_tokens=8, do_sample=False, num_beams=1, pad_token_id=tok.pad_token_id,
    )
    assert gen.shape[0] == len(texts)
    ok(f"{model_id}: generate() ok, out shape={tuple(gen.shape)}")

    # embeddings (with targets and without)
    z_enc, z_dec = extract_embeddings(
        model, tok, bundle.id_test["text"][:8], targets=bundle.id_test["target"][:8],
        batch_size=4, max_input_len=128, max_target_len=32,
    )
    assert z_enc.shape[0] == 8 and z_dec.shape[0] == 8
    assert np.isfinite(z_enc).all() and np.isfinite(z_dec).all(), "non-finite embeddings"
    z_enc_g, z_dec_g = extract_embeddings(
        model, tok, bundle.id_test["text"][:4], targets=None, batch_size=4,
        gen_max_new_tokens=8,
    )
    assert np.isfinite(z_enc_g).all() and np.isfinite(z_dec_g).all()
    ok(f"{model_id}: extract_embeddings z_enc{z_enc.shape} z_dec{z_dec.shape} finite (teacher-forced + generated)")
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def test_models(bundle):
    section("STEP 3: model wrappers + embeddings")
    _exercise_model("facebook/bart-base", "encoder_decoder", bundle)
    _exercise_model("gpt2", "decoder_only", bundle)


if __name__ == "__main__":
    print("device:", "cuda" if torch.cuda.is_available() else "cpu",
          "| CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
    test_config()
    b = test_data()
    test_models(b)
    print("\nALL SMOKE CHECKS PASSED")
