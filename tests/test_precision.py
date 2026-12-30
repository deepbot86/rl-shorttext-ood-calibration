"""Post-training must update fp32 weights. Casting the whole model to bf16 (the old >0.7B
path) leaves no fp32 master copy, and lr-sized updates round away: OLMo-1B and
TinyLlama-1.1B came out of RL bit-identical in accuracy with KL 0 throughout.

  pytest tests/test_precision.py
"""

import os
import re
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_rl_algos import _bundle, _cfg, _save_tiny_checkpoint  # noqa: E402


def _adam_steps(dtype, lr=1e-6, steps=10):
    torch.manual_seed(0)
    lin = torch.nn.Linear(64, 64).to(dtype)
    lin.weight.data.uniform_(0.5, 1.0)          # weights of order 1, as in a pretrained layer
    before = lin.weight.detach().clone()
    opt = torch.optim.Adam(lin.parameters(), lr=lr)
    x = torch.randn(8, 64, dtype=dtype)
    for _ in range(steps):
        opt.zero_grad()
        lin(x).float().pow(2).mean().backward()
        opt.step()
    return (lin.weight.detach().float() != before.float()).float().mean().item()


def test_bf16_weights_drop_lr_sized_updates_that_fp32_keeps():
    """The failure mechanism: with Adam the step is ~lr per weight; at lr 1e-6 that is far
    below bf16's resolution near 1 (2^-8), so nothing moves."""
    assert _adam_steps(torch.float32) > 0.99
    assert _adam_steps(torch.bfloat16) == 0.0


@pytest.mark.parametrize("path", ["calib/rl/entropy_trainer.py", "calib/rl/distance_trainer.py"])
def test_no_post_training_path_casts_the_model_to_half_precision(path):
    src = open(os.path.join(ROOT, path)).read()
    assert not re.search(r"\.to\(\s*torch\.(bfloat16|float16|half)\s*\)|\.(bfloat16|half)\(\)", src), path


@pytest.mark.parametrize("family", ["encoder_decoder", "decoder_only"])
def test_rl_checkpoints_are_saved_in_fp32_and_changed(family, tmp_path):
    from calib.models import load_temp_value_model
    from calib.rl import run_entropy_rl

    sft = _save_tiny_checkpoint(family, tmp_path / "sft")
    torch.manual_seed(0)
    rl = run_entropy_rl(_cfg(sft, tmp_path, "self_critical"), sft, bundle=_bundle(),
                        out_dir=str(tmp_path / "rl"))
    base, _ = load_temp_value_model(sft, family=family)
    for out in (rl,):
        m, _ = load_temp_value_model(out, family=family)
        sd, b = m.pretrained_model.state_dict(), base.pretrained_model.state_dict()
        assert all(v.dtype == torch.float32 for v in sd.values() if v.is_floating_point()), out
        assert any(not torch.equal(sd[k], b[k]) for k in sd), out
