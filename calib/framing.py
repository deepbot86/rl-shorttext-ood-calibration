"""calib.framing — one place that defines how a short-text input becomes a prompt.

SFT, RL, and eval must construct prompts identically or the policy silently breaks.
We keep the original scripts' framing: prepend the task token to the raw text. Same
template for both families (the encoder-decoder target goes to the decoder; the
decoder-only target is the continuation). A decoder-only answer separator is left as
a future ablation (TODO) to avoid diverging from the already-validated eval prompt.
"""

from __future__ import annotations


def build_input(task_token: str, text: str, family: str = "encoder_decoder") -> str:
    tt = f"{task_token} " if task_token else ""
    return f"{tt}{text}".strip()
