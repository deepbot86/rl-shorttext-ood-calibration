"""calib.models.embeddings — encoder/decoder embedding extraction for both families.

`extract_embeddings(model, tokenizer, texts, targets=None) -> (z_enc, z_dec)`

These pooled representations feed the GMM in DARL and the static Mahalanobis
baseline (Ren et al. 2023). Hidden states
are pre-logits, so temperature scaling does not affect them; we read them from
the underlying backbone (`model.pretrained_model` if a wrapper is passed).

  * encoder-decoder: z_enc = mean-pooled encoder last hidden state over the input;
    z_dec = mean-pooled decoder last hidden state over the output (teacher-forced
    on `targets` if given, else on a greedy generation).
  * decoder-only: z_enc = mean-pooled last hidden state over the PROMPT tokens;
    z_dec = mean-pooled last hidden state over the CONTINUATION tokens.

Returns CPU float64 numpy arrays (the GMM is fit off-GPU in float64 for
numerical stability).
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch

from calib.framing import causal_target
from calib.models.temp_head import masked_mean


def _base(model):
    return getattr(model, "pretrained_model", model)


def _real_positions(hidden, mask):
    """Drop the virtual-token positions a prompt-tuned model prepends, so `hidden`
    lines up with the token mask again."""
    extra = hidden.size(1) - mask.size(1)
    return hidden[:, extra:] if extra > 0 else hidden


def select_space(z_enc, z_dec, space: str = "concat"):
    """The embedding the distance methods use: the input half, the label half, or both
    concatenated. Works on numpy arrays and torch tensors alike."""
    if space == "encoder":
        return z_enc
    if space == "decoder":
        return z_dec
    if space != "concat":
        raise ValueError(f"unknown embed_space {space!r}")
    if isinstance(z_enc, np.ndarray):
        return np.concatenate([z_enc, z_dec], axis=1)
    return torch.cat([z_enc, z_dec], dim=1)


def _is_enc_dec(base) -> bool:
    return bool(getattr(base.config, "is_encoder_decoder", False))


@torch.no_grad()
def _enc_dec_embeddings(
    base, tokenizer, texts, targets, max_input_len, max_target_len, gen_max_new_tokens, device
):
    enc = tokenizer(
        list(texts), max_length=max_input_len, truncation=True, padding=True,
        return_tensors="pt",
    ).to(device)

    if targets is None:
        gen = base.generate(
            input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
            max_new_tokens=gen_max_new_tokens, do_sample=False, num_beams=1,
        )
        labels = gen[:, 1:] if gen.size(1) > 1 else gen  # drop decoder start
    else:
        lab = tokenizer(
            text_target=list(targets), max_length=max_target_len, truncation=True,
            padding=True, return_tensors="pt",
        )
        labels = lab["input_ids"].to(device)

    pad_id = tokenizer.pad_token_id
    # decoder input = [start] + labels, EOS included for every row. Shifting the padded
    # label matrix as it is would drop the last column, i.e. the EOS of the longest row.
    labels = torch.cat([labels, labels.new_full((labels.size(0), 1), pad_id)], dim=1)
    dec_in = base.prepare_decoder_input_ids_from_labels(labels=labels)
    dec_mask = (dec_in != pad_id).long()

    out = base(
        input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
        decoder_input_ids=dec_in, output_hidden_states=True, return_dict=True,
        use_cache=False,
    )
    z_enc = masked_mean(_real_positions(out.encoder_last_hidden_state, enc["attention_mask"]),
                        enc["attention_mask"])
    z_dec = masked_mean(_real_positions(out.decoder_hidden_states[-1], dec_mask), dec_mask)
    return z_enc, z_dec


@torch.no_grad()
def _causal_embeddings(
    base, tokenizer, texts, targets, max_input_len, max_target_len, gen_max_new_tokens, device
):
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    prompt_ids: List[List[int]] = [
        tokenizer(t, max_length=max_input_len, truncation=True)["input_ids"] for t in texts
    ]

    if targets is None:
        # greedy-generate a short continuation per example, then read hidden states
        cont_ids: List[List[int]] = []
        for pid in prompt_ids:
            inp = torch.tensor([pid], device=device)
            g = base.generate(
                input_ids=inp, attention_mask=torch.ones_like(inp),
                max_new_tokens=gen_max_new_tokens, do_sample=False, num_beams=1,
                pad_token_id=pad_id,
            )
            cont_ids.append(g[0, len(pid):].tolist())
    else:
        cont_ids = [
            tokenizer(causal_target(t), max_length=max_target_len, truncation=True,
                      add_special_tokens=False)["input_ids"]
            for t in targets
        ]
        # fine-tuning ends the label with EOS, and so does a generated continuation unless
        # the label fills the whole budget (generation stops at max_target_len tokens)
        if tokenizer.eos_token_id is not None:
            cont_ids = [c + [tokenizer.eos_token_id] if len(c) < max_target_len else c
                        for c in cont_ids]
        cont_ids = [c if len(c) > 0 else [pad_id] for c in cont_ids]

    full, prompt_lens, cont_lens = [], [], []
    for pid, cid in zip(prompt_ids, cont_ids):
        full.append(pid + cid)
        prompt_lens.append(len(pid))
        cont_lens.append(len(cid))
    T = max(len(f) for f in full)
    input_ids = torch.full((len(full), T), pad_id, dtype=torch.long)
    attn = torch.zeros((len(full), T), dtype=torch.long)
    for i, f in enumerate(full):
        input_ids[i, : len(f)] = torch.tensor(f, dtype=torch.long)
        attn[i, : len(f)] = 1
    input_ids, attn = input_ids.to(device), attn.to(device)

    out = base(input_ids=input_ids, attention_mask=attn,
               output_hidden_states=True, return_dict=True, use_cache=False)
    hidden = _real_positions(out.hidden_states[-1], attn)  # [B,T,D]

    ar = torch.arange(T, device=device).unsqueeze(0)
    plens = torch.tensor(prompt_lens, device=device).unsqueeze(1)
    clens = torch.tensor(cont_lens, device=device).unsqueeze(1)
    prompt_mask = (ar < plens).long()
    cont_mask = ((ar >= plens) & (ar < plens + clens)).long()
    z_enc = masked_mean(hidden, prompt_mask)
    z_dec = masked_mean(hidden, cont_mask)
    return z_enc, z_dec


@torch.no_grad()
def extract_embeddings(
    model,
    tokenizer,
    texts: List[str],
    targets: Optional[List[str]] = None,
    batch_size: int = 32,
    max_input_len: int = 128,
    max_target_len: int = 32,
    gen_max_new_tokens: int = 16,
    prefix: Optional[str] = None,
    as_numpy: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (z_enc, z_dec). If `prefix` is given (e.g. the task token) it is
    prepended to each input to match the SFT/RL framing."""
    base = _base(model)
    base.eval()
    device = next(base.parameters()).device
    enc_dec = _is_enc_dec(base)

    if prefix:
        texts = [f"{prefix} {t}".strip() for t in texts]

    z_enc_all, z_dec_all = [], []
    for i in range(0, len(texts), batch_size):
        bt = texts[i : i + batch_size]
        bg = None if targets is None else targets[i : i + batch_size]
        fn = _enc_dec_embeddings if enc_dec else _causal_embeddings
        z_enc, z_dec = fn(
            base, tokenizer, bt, bg, max_input_len, max_target_len,
            gen_max_new_tokens, device,
        )
        z_enc_all.append(z_enc.float().cpu())
        z_dec_all.append(z_dec.float().cpu())

    z_enc = torch.cat(z_enc_all, 0)
    z_dec = torch.cat(z_dec_all, 0)
    if as_numpy:
        return z_enc.numpy().astype(np.float64), z_dec.numpy().astype(np.float64)
    return z_enc, z_dec
