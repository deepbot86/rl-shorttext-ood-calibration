"""calib.eval — unified evaluation harness.

Runs a (base / SFT / RL) model over the ID test, near-OOD test, and far-OOD test
splits of a TaskBundle, and in ONE generation pass computes every baseline OOD
score (entropy, MSP, energy) plus static Mahalanobis from embeddings, optional
MC-Dropout, calibration (ECE / Inf-ECE / Brier / NLL), selective-generation
(AURC / E-AURC / coverage@risk), and ID task quality. Emits results.json, with a `baselines` block so a single SFT eval
populates all the comparison methods at once.

Scoring is method-agnostic; cfg.method only selects which score is the headline
"ood" column.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Dict, List, Optional

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

from calib import metrics as M
from calib.baselines.detectors import (
    TS_GRID,
    MahalanobisDetector, batch_logit_scores, fit_temperature,
    mc_dropout_predictive_entropy,
)
from calib.config import ExperimentConfig, empty_results, init_run, write_results
from calib.data import TaskBundle, load_bundle
from calib.framing import causal_target
from calib.models import detect_family, extract_embeddings, load_temp_value_model
from calib.models.embeddings import select_space
from calib.models.plain_wrapper import peft_prompt_offset

logger = logging.getLogger(__name__)

# OOD scores that are "higher = more OOD"; the harness computes all of them.
_OOD_SCORE_KEYS = ["entropy", "msp_ood", "energy", "mahalanobis"]
_METHOD_TO_SCORE = {
    "entropy_rl": "entropy", "msp": "msp_ood", "temp_scaling": "msp_ood",
    "energy": "energy", "mc_dropout": "mc_dropout", "mahalanobis_static": "mahalanobis",
    "distance_rl": "darl_dmin", "combined": "darl_dmin", "baselines": "mahalanobis",
}


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #
def _load_model(cfg: ExperimentConfig, checkpoint: Optional[str]):
    path = checkpoint or cfg.model

    # prompt/prefix adapter checkpoint: reload frozen base (SFT) + adapter + temp head
    if os.path.exists(os.path.join(str(path), "adapter_config.json")):
        import json as _json
        from calib.models.plain_wrapper import load_plain_temp_with_adapter
        meta = _json.loads(open(os.path.join(str(path), "rl_meta.json")).read())
        sft_path = meta["sft_path"]
        family = detect_family(sft_path)
        tok = AutoTokenizer.from_pretrained(path, cache_dir=cfg.cache_dir)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        if family == "decoder_only":
            tok.padding_side = "left"
        model = load_plain_temp_with_adapter(sft_path, path, family,
                                             tau_min=cfg.entropy.tau_min, tau_max=cfg.entropy.tau_max)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device); model.eval()
        return model, model.pretrained_model, model.generate, tok, family, device

    family = cfg.model_family if cfg.model_family != "auto" else detect_family(path)
    tok = AutoTokenizer.from_pretrained(path, cache_dir=cfg.cache_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if family == "decoder_only":
        tok.padding_side = "left"  # correct batched generation for decoder-only

    has_temp_head = os.path.exists(os.path.join(str(path), "temperature_head.pt"))
    use_wrapper = cfg.method in ("entropy_rl", "distance_rl", "combined") or has_temp_head
    if use_wrapper:
        model, family = load_temp_value_model(
            path, family=family, tau_min=cfg.entropy.tau_min, tau_max=cfg.entropy.tau_max
        )
        base = model.pretrained_model
        gen = model.generate
    else:
        cls = AutoModelForSeq2SeqLM if family == "encoder_decoder" else AutoModelForCausalLM
        model = cls.from_pretrained(path, cache_dir=cfg.cache_dir)
        base = model
        gen = model.generate
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    return model, base, gen, tok, family, device


# --------------------------------------------------------------------------- #
# Generation + per-example scores for one split
# --------------------------------------------------------------------------- #
@torch.no_grad()
def _generate_split(gen, base, tok, texts, prefix, family, device, cfg, batch_size=16):
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id
    inputs = [f"{prefix} {t}".strip() if prefix else t for t in texts]

    preds: List[str] = []
    ent, msp_ood, energy, msp_conf, ppl, ent_grid = [], [], [], [], [], []
    for i in range(0, len(inputs), batch_size):
        chunk = inputs[i : i + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True,
                  max_length=cfg.max_input_len).to(device)
        out = gen(
            input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
            max_new_tokens=cfg.max_target_len, do_sample=False, num_beams=1,
            pad_token_id=pad_id, output_scores=True, return_dict_in_generate=True,
        )
        seqs = out.sequences
        scores_list = list(out.scores)  # T x [B,V]
        T = len(scores_list)
        if family == "encoder_decoder":
            gen_tokens = seqs[:, 1 : 1 + T]
        else:
            gen_tokens = seqs[:, enc["input_ids"].size(1) : enc["input_ids"].size(1) + T]

        # gen_mask: 1 up to and including the first EOS, else 0
        B = gen_tokens.size(0)
        gen_mask = torch.ones(B, T, device=device)
        if eos_id is not None and T > 0:
            is_eos = (gen_tokens == eos_id).int()
            first_eos = torch.where(is_eos.any(1), is_eos.argmax(1), torch.full((B,), T - 1, device=device))
            ar = torch.arange(T, device=device).unsqueeze(0)
            gen_mask = (ar <= first_eos.unsqueeze(1)).float()

        s = batch_logit_scores(scores_list, gen_mask, temperatures=TS_GRID)
        ent_grid.append(s["entropy_grid"])
        ent.append(s["entropy"]); msp_ood.append(s["msp_ood"])
        energy.append(s["energy"]); msp_conf.append(s["msp_conf"])

        # sequence perplexity proxy of the greedy tokens
        if T > 0:
            logp = torch.log_softmax(torch.stack(scores_list, 1).float(), dim=-1)  # [B,T,V]
            tok_lp = logp.gather(-1, gen_tokens.unsqueeze(-1)).squeeze(-1)  # [B,T]
            denom = gen_mask.sum(1).clamp_min(1)
            nll = -(tok_lp * gen_mask).sum(1) / denom
            ppl.append(torch.exp(nll.clamp(max=20)).cpu().numpy())
        else:
            ppl.append(np.ones(B))

        preds.extend(tok.batch_decode(gen_tokens, skip_special_tokens=True))

    return {
        "pred": [p.strip() for p in preds],
        "entropy": np.concatenate(ent) if ent else np.zeros(0),
        "entropy_grid": np.concatenate(ent_grid) if ent_grid else np.zeros((0, len(TS_GRID))),
        "msp_ood": np.concatenate(msp_ood) if msp_ood else np.zeros(0),
        "msp_conf": np.concatenate(msp_conf) if msp_conf else np.zeros(0),
        "energy": np.concatenate(energy) if energy else np.zeros(0),
        "ppl": np.concatenate(ppl) if ppl else np.zeros(0),
    }


# --------------------------------------------------------------------------- #
# Teacher-forced token stats (Inf-ECE + temperature scaling + ID logprob)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def _teacher_forced_stats(model, tok, texts, targets, prefix, family, device, cfg, cap=500):
    """Token-level confidences / correctness and first-label-token logits with the gold
    label teacher-forced. `model` is the model as it is evaluated: for a calibrated
    checkpoint the wrapper, so the logits carry its temperature."""
    texts, targets = texts[:cap], targets[:cap]
    base = getattr(model, "pretrained_model", model)
    pad_id = tok.pad_token_id
    tok_conf: List[float] = []
    tok_correct: List[float] = []
    first_logits: List[np.ndarray] = []
    first_labels: List[int] = []

    if family == "encoder_decoder":
        for i in range(0, len(texts), 16):
            ct = [f"{prefix} {t}".strip() if prefix else t for t in texts[i : i + 16]]
            cg = targets[i : i + 16]
            enc = tok(ct, return_tensors="pt", padding=True, truncation=True,
                      max_length=cfg.max_input_len).to(device)
            lab = tok(text_target=cg, return_tensors="pt", padding=True, truncation=True,
                      max_length=cfg.max_target_len)["input_ids"].to(device)
            dec_in = base.prepare_decoder_input_ids_from_labels(labels=lab)
            logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                           decoder_input_ids=dec_in)[0]  # [B,Lt,V]
            p = torch.softmax(logits.float(), -1)
            conf, pred = p.max(-1)
            mask = (lab != pad_id)
            correct = (pred == lab) & mask
            tok_conf.extend(conf[mask].cpu().numpy().tolist())
            tok_correct.extend(correct[mask].float().cpu().numpy().tolist())
            # BART labels start with a constant BOS: use the first token that varies
            k = int(tok.bos_token_id is not None and lab.size(1) > 1
                    and bool((lab[:, 0] == tok.bos_token_id).all()))
            first_logits.append(logits[:, k, :].float().cpu().numpy())
            first_labels.extend(lab[:, k].cpu().numpy().tolist())
    else:  # decoder-only, per-example to keep position alignment simple
        off = peft_prompt_offset(base, family)   # prompt tuning prepends virtual tokens
        for t, g in zip(texts, targets):
            pid = tok(f"{prefix} {t}".strip() if prefix else t, truncation=True,
                      max_length=cfg.max_input_len)["input_ids"]
            gid = tok(causal_target(g), truncation=True, max_length=cfg.max_target_len,
                      add_special_tokens=False)["input_ids"]
            if tok.eos_token_id is not None:    # the label ends with EOS, as in fine-tuning
                gid = gid + [tok.eos_token_id]
            if len(gid) == 0:
                continue
            full = torch.tensor([pid + gid], device=device)
            scoped = hasattr(model, "set_tau_prompt_lengths")
            if scoped:      # the temperature is a function of the prompt, as in generation
                model.set_tau_prompt_lengths(torch.tensor([len(pid)], device=device))
            try:
                logits = model(input_ids=full, attention_mask=torch.ones_like(full))[0][0].float()  # [off+L,V]
            finally:
                if scoped:
                    model.set_tau_prompt_lengths(None)
            # logits[off+k] predicts token k+1; target token j sits at index len(pid)+j
            for j, gtok in enumerate(gid):
                pos = off + len(pid) + j - 1
                if pos < 0:
                    continue
                dist = torch.softmax(logits[pos], -1)
                conf, pred = dist.max(-1)
                tok_conf.append(float(conf))
                tok_correct.append(1.0 if int(pred) == int(gtok) else 0.0)
                if j == 0:
                    first_logits.append(logits[pos].cpu().numpy()[None, :])
                    first_labels.append(int(gtok))

    fl = np.concatenate(first_logits, 0) if first_logits else np.zeros((0, 1))
    return (np.array(tok_conf), np.array(tok_correct), fl, np.array(first_labels))


# --------------------------------------------------------------------------- #
# Main entry
# --------------------------------------------------------------------------- #
def run_eval(
    cfg: ExperimentConfig,
    checkpoint: Optional[str] = None,
    bundle: Optional[TaskBundle] = None,
    mc_passes: int = 0,
    md_fit_size: Optional[int] = None,
    write: bool = True,
) -> Dict:
    t0 = time.time()
    model, base, gen, tok, family, device = _load_model(cfg, checkpoint)
    prefix = cfg.task_token

    if bundle is None:
        bundle = load_bundle(cfg.dataset, cfg.cache_dir, seed=cfg.seed,
                             smoke=cfg.smoke, smoke_size=cfg.smoke_size,
                             holdout_val=cfg.holdout_val, val_size=cfg.val_size)

    splits = {"id": bundle.id_test, "near": bundle.near_ood_test, "far": bundle.far_ood_test}
    gen_out = {k: _generate_split(gen, base, tok, ds["text"], prefix, family, device, cfg)
               for k, ds in splits.items() if ds is not None and len(ds) > 0}

    # --- static Mahalanobis: fit on ID train embeddings, score every split ---
    md = None
    z_md: Dict[str, np.ndarray] = {}
    z_emb: Dict[str, np.ndarray] = {}
    try:
        id_train = bundle.id_train
        if md_fit_size is not None and len(id_train) > md_fit_size:
            id_train = id_train.shuffle(seed=cfg.seed).select(range(md_fit_size))
        ztr_e, ztr_d = extract_embeddings(model, tok, id_train["text"],
                                          targets=id_train["target"], prefix=prefix,
                                          max_input_len=cfg.max_input_len, max_target_len=cfg.max_target_len)
        Ztr = select_space(ztr_e, ztr_d, cfg.distance.embed_space)
        md = MahalanobisDetector(reg_covar=cfg.distance.reg_covar).fit(Ztr)
        for k, ds in splits.items():
            if ds is None or len(ds) == 0:
                continue
            ze, zd = extract_embeddings(model, tok, ds["text"], targets=None, prefix=prefix,
                                        gen_max_new_tokens=min(16, cfg.max_target_len),
                                        max_input_len=cfg.max_input_len)
            Z = select_space(ze, zd, cfg.distance.embed_space)
            z_emb[k] = Z
            z_md[k] = md.score(Z)
            gen_out[k]["mahalanobis"] = z_md[k]
    except Exception as e:  # fail loud but don't lose the rest of the eval
        logger.error("Mahalanobis baseline failed: %s", e)

    # --- DARL d_min from the saved dual GMM (the learned distance score) ---
    gmm_path = os.path.join(str(checkpoint or cfg.model), "dual_gmm.pkl")
    if z_emb and os.path.exists(gmm_path):
        try:
            from calib.rl.gmm import DualGMM
            dual = DualGMM.load(gmm_path)
            for k, Z in z_emb.items():
                gen_out[k]["darl_dmin"] = dual.d_min(Z, which=cfg.distance.score_gmm)
        except Exception as e:
            logger.error("DARL d_min scoring failed: %s", e)

    # --- optional MC-Dropout predictive entropy ---
    score_keys = list(_OOD_SCORE_KEYS)
    if "darl_dmin" in gen_out.get("id", {}):
        score_keys.append("darl_dmin")
    if mc_passes and mc_passes > 0:
        for k, ds in splits.items():
            if ds is None or len(ds) == 0:
                continue
            scores = []
            for i in range(0, len(ds), 16):
                ct = [f"{prefix} {t}".strip() if prefix else t for t in ds["text"][i : i + 16]]
                enc = tok(ct, return_tensors="pt", padding=True, truncation=True,
                          max_length=cfg.max_input_len).to(device)
                scores.append(mc_dropout_predictive_entropy(
                    model, enc["input_ids"], enc["attention_mask"], n_passes=mc_passes))
            gen_out[k]["mc_dropout"] = np.concatenate(scores)
        if "mc_dropout" not in score_keys:
            score_keys.append("mc_dropout")

    # --- OOD detection: every score, near + far ---
    def _ood_for(score_key, ood_key):
        if score_key not in gen_out["id"] or ood_key not in gen_out:
            return None
        s = np.concatenate([gen_out["id"][score_key], gen_out[ood_key][score_key]])
        y = np.concatenate([np.zeros(len(gen_out["id"][score_key])),
                            np.ones(len(gen_out[ood_key][score_key]))])
        return M.ood_detection_metrics(s, y)

    baselines: Dict[str, Dict] = {}
    for sk in score_keys:
        if sk not in gen_out["id"]:
            continue
        baselines[sk] = {"near": _ood_for(sk, "near"), "far": _ood_for(sk, "far")}

    primary = _METHOD_TO_SCORE.get(cfg.method, "entropy")
    for fb in (primary, "mahalanobis", "entropy"):
        if fb in gen_out["id"]:
            primary = fb
            break

    # --- ID quality + calibration + selective ---
    id_targets = [s.strip().lower() for s in bundle.id_test["target"]]
    id_preds = [p.lower() for p in gen_out["id"]["pred"]]
    correct = np.array([float(p == t) for p, t in zip(id_preds, id_targets)])
    from sklearn.metrics import f1_score
    quality = {
        "accuracy": float(correct.mean()) if len(correct) else float("nan"),
        "macro_f1": float(f1_score(id_targets, id_preds, average="macro", zero_division=0))
        if len(correct) else float("nan"),
        "bleu": None, "rougeL": None,
    }
    id_conf = gen_out["id"]["msp_conf"]
    tok_conf, tok_correct, first_logits, first_labels = _teacher_forced_stats(
        model, tok, bundle.id_test["text"], bundle.id_test["target"], prefix, family, device, cfg)
    calibration = M.calibration_metrics(id_conf, correct, n_bins=15,
                                        token_confidences=tok_conf, token_correct=tok_correct)
    # temperature-scaling baseline ECE (Guo): fit T on first-token logits/labels
    if len(first_logits) > 1:
        T = fit_temperature(first_logits, first_labels)
        scaled_conf = np.clip(id_conf ** (1.0 / T), 1e-6, 1.0)
        calibration["ece_temp_scaled"] = M.expected_calibration_error(scaled_conf, correct, 15)
        calibration["temperature"] = float(T)
        # global temperature scaling as an OOD baseline: the same greedy outputs, scored by
        # entropy at the single fitted T (greedy decoding does not depend on T)
        g = int(np.argmin(np.abs(TS_GRID - T)))
        for k in gen_out:
            if "entropy_grid" in gen_out[k] and len(gen_out[k]["entropy_grid"]):
                gen_out[k]["entropy_ts"] = gen_out[k]["entropy_grid"][:, g]
        if "entropy_ts" in gen_out.get("id", {}):
            baselines["entropy_ts"] = {"near": _ood_for("entropy_ts", "near"),
                                       "far": _ood_for("entropy_ts", "far")}
    selective = M.selective_metrics(id_conf, correct)

    # --- diagnostics ---
    id_ent = float(np.mean(gen_out["id"]["entropy"])) if len(gen_out["id"]["entropy"]) else float("nan")
    ood_ent = float(np.mean(gen_out["near"]["entropy"])) if "near" in gen_out else float("nan")
    spearman_dmin_ppl = float("nan")
    if md is not None and z_md:
        all_md = np.concatenate([z_md[k] for k in z_md])
        all_ppl = np.concatenate([gen_out[k]["ppl"] for k in z_md])
        spearman_dmin_ppl = M.spearman(all_md, all_ppl)
    diagnostics = {
        "id_entropy_mean": id_ent, "ood_entropy_mean": ood_ent,
        "entropy_gap": (ood_ent - id_ent) if np.isfinite(ood_ent) else float("nan"),
        "spearman_dmin_ppl": spearman_dmin_ppl,
    }

    # --- assemble results.json ---
    res = empty_results(cfg)
    res["ood"] = baselines.get(primary, {}).get("near") or res["ood"]
    res["ood_far"] = baselines.get(primary, {}).get("far")
    res["ood_primary_score"] = primary
    res["baselines"] = baselines
    res["calibration"] = calibration
    res["selective"] = selective
    res["quality"] = quality
    res["diagnostics"] = diagnostics
    res["eval_seconds"] = round(time.time() - t0, 1)
    res["split_sizes"] = {k: len(v) for k, v in splits.items() if v is not None}

    # carry trainable-param accounting from training (PEFT table column)
    meta_path = os.path.join(str(checkpoint or cfg.model), "rl_meta.json")
    if os.path.exists(meta_path):
        try:
            import json as _json
            meta = _json.loads(open(meta_path).read())
            res["trainable_params"] = meta.get("trainable_params")
            res["trainable_pct"] = meta.get("trainable_pct")
            res["rl_algo"] = meta.get("rl_algo")
        except Exception:
            pass

    if write:
        run_dir = init_run(cfg)
        write_results(run_dir, res)
        logger.info("Wrote %s", run_dir / "results.json")
    return res
