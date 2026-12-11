"""calib.data.lengths — token-length statistics per split.

The paper's whole premise is short text, so we substantiate it with a
median / 95th-percentile token-length table (appendix). This util computes
those stats for any TaskBundle.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np


def _token_lengths(texts: List[str], tokenizer) -> np.ndarray:
    if tokenizer is None:
        # whitespace fallback so the util works without a model loaded
        return np.array([len(t.split()) for t in texts], dtype=np.int32)
    enc = tokenizer(list(texts), add_special_tokens=False)
    return np.array([len(ids) for ids in enc["input_ids"]], dtype=np.int32)


def _stats(lengths: np.ndarray) -> Dict[str, float]:
    if len(lengths) == 0:
        return {"n": 0, "median": 0.0, "mean": 0.0, "p95": 0.0, "max": 0}
    return {
        "n": int(len(lengths)),
        "median": float(np.median(lengths)),
        "mean": float(np.mean(lengths)),
        "p95": float(np.percentile(lengths, 95)),
        "max": int(np.max(lengths)),
    }


def report_length_stats(bundle, tokenizer=None, unit: str | None = None) -> Dict[str, Any]:
    """Return per-split length stats for a TaskBundle.

    `unit` is recorded for the table caption ('tokens' if a tokenizer is given,
    else 'whitespace words').
    """
    unit = unit or ("tokens" if tokenizer is not None else "words")
    out: Dict[str, Any] = {"unit": unit, "splits": {}}
    for split_name in ["id_train", "id_test", "ood_train", "near_ood_test", "far_ood_test"]:
        ds = getattr(bundle, split_name, None)
        if ds is None or len(ds) == 0:
            continue
        out["splits"][split_name] = _stats(_token_lengths(ds["text"], tokenizer))
    return out
