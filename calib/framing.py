"""calib.framing — one place that defines how a short-text input becomes a prompt.

SFT, RL, and eval must construct prompts identically or the policy silently breaks.
The task token is prepended to the raw text. Same template for both families (the
encoder-decoder target goes to the decoder; the decoder-only target is the
continuation).
"""

from __future__ import annotations


def build_input(task_token: str, text: str, family: str = "encoder_decoder") -> str:
    tt = f"{task_token} " if task_token else ""
    return f"{tt}{text}".strip()


def causal_target(target: str) -> str:
    """The label as a decoder-only model is trained to continue the prompt with it.
    The leading space matters: byte-level BPE tokenises "translate" and " translate"
    differently, so every teacher-forced use of a label must go through here."""
    return " " + target
