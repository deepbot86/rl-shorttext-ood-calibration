"""calib.data.loaders — canonical short-text dataset interface.

Every task yields a `TaskBundle` whose splits are `datasets.Dataset`s with the
columns:

    text   (str)  : raw short input (task token is prepended later, at tokenize time)
    target (str)  : supervision string for the generation framing (intent name,
                    sentiment word, paraphrase, ...). For OOD examples this is the
                    true source name when available, else "oos".
    label  (int)  : ID class id; -1 for OOD / out-of-label-space examples
    is_ood (bool) : False for ID, True for OOD

The same loaders are used for SFT (ID train only — never leak OOD into SFT),
RL (ID + near-OOD OOD pool), and evaluation (ID test vs near/far OOD test).

Dataset revisions: HF caches under the project `cache_dir`. We pass
`trust_remote_code=True` only for the script-based loaders that need it
(clinc_oos, trec, atis); this is why datasets is pinned to 2.x.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
from datasets import Dataset, concatenate_datasets, load_dataset

from calib.data.ood_pairings import get_pairing, pairing_names

logger = logging.getLogger(__name__)

CANONICAL_COLUMNS = ["text", "target", "label", "is_ood"]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _canonical(
    texts: List[str],
    targets: List[str],
    labels: List[int],
    is_ood: bool,
) -> Dataset:
    n = len(texts)
    assert len(targets) == n and len(labels) == n, "ragged canonical columns"
    return Dataset.from_dict(
        {
            "text": list(texts),
            "target": list(targets),
            "label": list(labels),
            "is_ood": [bool(is_ood)] * n,
        }
    )


def _maybe_subsample(ds: Dataset, n: Optional[int], seed: int) -> Dataset:
    if n is not None and len(ds) > n:
        return ds.shuffle(seed=seed).select(range(n))
    return ds


# --------------------------------------------------------------------------- #
# source loaders -> {split: canonical Dataset}, plus label_names
# Each returns (splits_dict, label_names). `which` selects the slice of interest
# for a multi-purpose source (e.g. clinc in_scope vs oos).
# --------------------------------------------------------------------------- #
def _load_clinc(cache_dir: str, which: str) -> tuple[Dict[str, Dataset], List[str]]:
    """which in {'in_scope', 'oos'}. OOS = intent id 150 (built-in OOD class)."""
    ds = load_dataset("clinc_oos", "plus", cache_dir=cache_dir, trust_remote_code=True)
    names = list(ds["train"].features["intent"].names)  # 151; index 150 == 'oos'
    oos_id = names.index("oos")
    out: Dict[str, Dataset] = {}
    for split in ["train", "validation", "test"]:
        rows = ds[split]
        keep_text, keep_tgt, keep_lab = [], [], []
        for ex in rows:
            is_oos = ex["intent"] == oos_id
            if which == "oos" and not is_oos:
                continue
            if which == "in_scope" and is_oos:
                continue
            keep_text.append(ex["text"])
            if which == "oos":
                keep_tgt.append("oos")
                keep_lab.append(-1)
            else:
                keep_tgt.append(names[ex["intent"]])
                keep_lab.append(int(ex["intent"]))
        out[split] = _canonical(keep_text, keep_tgt, keep_lab, is_ood=(which == "oos"))
    label_names = [n for i, n in enumerate(names) if i != oos_id]
    return out, label_names


def _load_banking77(
    cache_dir: str, which: str, seed: int
) -> tuple[Dict[str, Dataset], List[str]]:
    """which in {'head_50','tail_27'}. No native OOD => seed-fixed intent split."""
    import random as _random

    ds = load_dataset("banking77", cache_dir=cache_dir, trust_remote_code=True)
    names = list(ds["train"].features["label"].names)  # 77
    order = list(range(len(names)))
    _random.Random(seed).shuffle(order)
    head = set(order[:50])
    keep = head if which == "head_50" else set(order[50:])
    is_ood = which == "tail_27"
    out: Dict[str, Dataset] = {}
    for split in ["train", "test"]:
        rows = ds[split]
        t, tg, lb = [], [], []
        for ex in rows:
            if ex["label"] not in keep:
                continue
            t.append(ex["text"])
            tg.append(names[ex["label"]])
            lb.append(-1 if is_ood else int(ex["label"]))
        out[split] = _canonical(t, tg, lb, is_ood=is_ood)
    out["validation"] = out["test"]  # banking77 has no val split
    label_names = [names[i] for i in sorted(head)]
    return out, label_names


def _load_sst2(cache_dir: str, as_ood: bool) -> tuple[Dict[str, Dataset], List[str]]:
    ds = load_dataset("glue", "sst2", cache_dir=cache_dir)
    names = ["negative", "positive"]
    out: Dict[str, Dataset] = {}
    # test split is unlabeled -> use validation for scored eval
    for split, src in [("train", "train"), ("validation", "validation"), ("test", "validation")]:
        rows = ds[src]
        t = [r["sentence"].strip() for r in rows]
        if as_ood:
            tg = ["oos"] * len(t)
            lb = [-1] * len(t)
        else:
            tg = [names[r["label"]] for r in rows]
            lb = [int(r["label"]) for r in rows]
        out[split] = _canonical(t, tg, lb, is_ood=as_ood)
    return out, names


def _load_trec(cache_dir: str, as_ood: bool, which: str | None = None,
               seed: int = 42) -> tuple[Dict[str, Dataset], List[str]]:
    """which=None -> all 6 coarse classes (ID task or far-OOD source).
    which='head_4'/'tail_2' -> seed-fixed coarse-class split for near-OOD."""
    ds = load_dataset("trec", cache_dir=cache_dir, trust_remote_code=True)
    lab_key = "coarse_label" if "coarse_label" in ds["train"].features else "label-coarse"
    names = list(ds["train"].features[lab_key].names)
    keep = None
    if which:
        import random as _random

        order = list(range(len(names)))
        _random.Random(seed).shuffle(order)
        keep = set(order[:4]) if "head" in which else set(order[4:])
        as_ood = as_ood or ("tail" in which)
    out: Dict[str, Dataset] = {}
    for split, src in [("train", "train"), ("validation", "test"), ("test", "test")]:
        rows = ds[src]
        t, tg, lb = [], [], []
        for r in rows:
            if keep is not None and r[lab_key] not in keep:
                continue
            t.append(r["text"].strip())
            if as_ood:
                tg.append("oos")
                lb.append(-1)
            else:
                tg.append(names[r[lab_key]])
                lb.append(int(r[lab_key]))
        out[split] = _canonical(t, tg, lb, is_ood=as_ood)
    label_names = [names[i] for i in sorted(keep)] if (keep and not as_ood) else names
    return out, label_names


def _load_massive(cache_dir: str, as_ood: bool, which: str | None = None,
                  seed: int = 42, locale: str = "en-US") -> tuple[Dict[str, Dataset], List[str]]:
    """MASSIVE intent (60 classes), median ~5 words. Multilingual locales enable
    a genuine cross-lingual far-OOD axis .
    which='head_40'/'tail_20' for held-out-intent near-OOD."""
    ds = load_dataset("AmazonScience/massive", locale, cache_dir=cache_dir, trust_remote_code=True)
    names = list(ds["train"].features["intent"].names)
    keep = None
    if which:
        import random as _random

        order = list(range(len(names)))
        _random.Random(seed).shuffle(order)
        keep = set(order[:40]) if "head" in which else set(order[40:])
        as_ood = as_ood or ("tail" in which)
    out: Dict[str, Dataset] = {}
    for split in ["train", "validation", "test"]:
        rows = ds[split]
        t, tg, lb = [], [], []
        for ex in rows:
            if keep is not None and ex["intent"] not in keep:
                continue
            t.append(ex["utt"].strip())
            if as_ood:
                tg.append("oos")
                lb.append(-1)
            else:
                tg.append(names[ex["intent"]])
                lb.append(int(ex["intent"]))
        out[split] = _canonical(t, tg, lb, is_ood=as_ood)
    label_names = [names[i] for i in sorted(keep)] if (keep and not as_ood) else names
    return out, label_names


def _load_snips(cache_dir: str, as_ood: bool, seed: int = 42) -> tuple[Dict[str, Dataset], List[str]]:
    """SNIPS built-in intents (10 classes, ~9w). Single split -> seed 80/20 split."""
    ds = load_dataset("snips_built_in_intents", cache_dir=cache_dir, trust_remote_code=True)
    base = ds["train"]
    names = list(base.features["label"].names)
    sp = base.train_test_split(test_size=0.2, seed=seed)
    out: Dict[str, Dataset] = {}
    for k, src in [("train", "train"), ("validation", "test"), ("test", "test")]:
        rows = sp[src]
        t = [r["text"].strip() for r in rows]
        if as_ood:
            tg, lb = ["oos"] * len(t), [-1] * len(t)
        else:
            tg = [names[r["label"]] for r in rows]
            lb = [int(r["label"]) for r in rows]
        out[k] = _canonical(t, tg, lb, is_ood=as_ood)
    return out, names


def _load_atis(cache_dir: str, as_ood: bool, which: str | None = None,
               seed: int = 42, head_min: int = 30) -> tuple[Dict[str, Dataset], List[str]]:
    """ATIS flight-domain intents (22 string intents, heavily imbalanced; ~11w).
    which=None  -> all examples (far-OOD source; existing usage).
    which='head'-> frequent intents (>=head_min train ex) as ID.
    which='tail'-> rare held-out intents as near-OOD."""
    from collections import Counter

    ds = load_dataset("tuetschek/atis", cache_dir=cache_dir, trust_remote_code=True)
    cnt = Counter(ds["train"]["intent"])
    head = {i for i, c in cnt.items() if c >= head_min}
    keep = None
    if which == "head":
        keep = head
    elif which == "tail":
        keep = set(cnt) - head
        as_ood = True
    is_ood = as_ood
    names = sorted(head)
    name2id = {n: i for i, n in enumerate(names)}
    out: Dict[str, Dataset] = {}
    test_src = "test" if "test" in ds else list(ds.keys())[-1]
    for split, src in [("train", "train"), ("validation", test_src), ("test", test_src)]:
        t, tg, lb = [], [], []
        for ex in ds[src]:
            it = ex["intent"]
            if keep is not None and it not in keep:
                continue
            txt = ex["text"]
            txt = " ".join(txt) if isinstance(txt, list) else txt
            t.append(txt.strip())
            if is_ood:
                tg.append("oos"); lb.append(-1)
            else:
                tg.append(it); lb.append(name2id.get(it, -1))
        out[split] = _canonical(t, tg, lb, is_ood=is_ood)
    return out, names


def _load_glue_paraphrase(
    cache_dir: str, name: str, as_ood: bool
) -> tuple[Dict[str, Dataset], List[str]]:
    """name in {'mrpc','qqp'}; paraphrase pairs with label==1."""
    ds = load_dataset("glue", name, cache_dir=cache_dir)
    s1 = "sentence1" if name == "mrpc" else "question1"
    s2 = "sentence2" if name == "mrpc" else "question2"
    out: Dict[str, Dataset] = {}
    splits = [("train", "train"), ("validation", "validation"), ("test", "validation")]
    for split, src in splits:
        rows = ds[src].filter(lambda ex: ex["label"] == 1)
        t = [r[s1].strip() for r in rows]
        tg = ["oos"] * len(t) if as_ood else [r[s2].strip() for r in rows]
        lb = [-1] * len(t)
        out[split] = _canonical(t, tg, lb, is_ood=as_ood)
    return out, ["paraphrase"]


# spec dispatch: a pairing leaf like {dataset: clinc_oos, intents: oos}
def _load_source(spec: Dict[str, Any], cache_dir: str, seed: int, as_ood: bool):
    name = spec.get("dataset")
    if name == "clinc_oos":
        which = "oos" if spec.get("intents") == "oos" else "in_scope"
        return _load_clinc(cache_dir, which)
    if name == "banking77":
        which = spec.get("intent_split", "head_50")
        which = "tail_27" if "tail" in which else "head_50"
        return _load_banking77(cache_dir, which, seed)
    if name == "sst2":
        return _load_sst2(cache_dir, as_ood)
    if name == "trec":
        return _load_trec(cache_dir, as_ood, which=spec.get("intent_split"), seed=seed)
    if name == "massive":
        return _load_massive(
            cache_dir, as_ood, which=spec.get("intent_split"), seed=seed,
            locale=spec.get("locale", "en-US"),
        )
    if name == "atis":
        return _load_atis(cache_dir, as_ood, which=spec.get("intent_split"), seed=seed)
    if name == "snips_built_in_intents":
        return _load_snips(cache_dir, as_ood, seed)
    if name in ("mrpc", "qqp"):
        return _load_glue_paraphrase(cache_dir, name, as_ood)
    raise ValueError(f"Unknown dataset source in pairing: {spec!r}")


# --------------------------------------------------------------------------- #
# Bundle
# --------------------------------------------------------------------------- #
@dataclass
class TaskBundle:
    name: str
    id_train: Dataset
    id_test: Dataset
    ood_train: Optional[Dataset]      # near-OOD pool for RL (OOD-labeled)
    near_ood_test: Optional[Dataset]
    far_ood_test: Optional[Dataset]
    label_names: List[str] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> Dict[str, int]:
        def _n(d):
            return 0 if d is None else len(d)
        return {
            "id_train": _n(self.id_train),
            "id_test": _n(self.id_test),
            "ood_train": _n(self.ood_train),
            "near_ood_test": _n(self.near_ood_test),
            "far_ood_test": _n(self.far_ood_test),
            "n_labels": len(self.label_names),
        }


def list_pairings() -> List[str]:
    return pairing_names()


ID_VAL_MAX_FRACTION = 0.2    # never take more than this share of ID train for validation
OOD_VAL_MAX_FRACTION = 0.5   # the near-OOD train pool also feeds RL: keep at least half


def holdout_split(bundle: "TaskBundle", val_size: int, seed: int) -> "TaskBundle":
    """Validation bundle for hyperparameter tuning, built from TRAIN data only.

    A seeded random slice of ID train becomes the ID evaluation split and a seeded slice
    of the near-OOD train pool the near-OOD evaluation split; both are removed from the
    data that fine-tuning, RL and the Gaussian fits see. Far-OOD sources only exist as
    test splits, so far-OOD is dropped. The test splits are never read."""
    def split(ds, n_max, frac):
        n = min(n_max, int(len(ds) * frac))
        if n < 1:
            raise ValueError(f"split of {len(ds)} rows is too small to hold out validation data")
        order = np.random.RandomState(seed + 7919).permutation(len(ds))
        return ds.select(sorted(order[n:].tolist())), ds.select(sorted(order[:n].tolist()))

    id_train, id_val = split(bundle.id_train, val_size, ID_VAL_MAX_FRACTION)
    ood_train = near_val = None
    if bundle.ood_train is not None and len(bundle.ood_train) > 0:
        ood_train, near_val = split(bundle.ood_train, val_size, OOD_VAL_MAX_FRACTION)
    return TaskBundle(
        name=bundle.name, id_train=id_train, id_test=id_val, ood_train=ood_train,
        near_ood_test=near_val, far_ood_test=None, label_names=bundle.label_names,
        meta={**bundle.meta, "holdout_val": True, "val_size": val_size,
              "n_id_val": len(id_val), "n_near_val": 0 if near_val is None else len(near_val)},
    )


def load_bundle(
    pairing: str,
    cache_dir: str,
    seed: int = 42,
    smoke: bool = False,
    smoke_size: int = 50,
    max_test: Optional[int] = None,
    holdout_val: bool = False,
    val_size: int = 600,
) -> TaskBundle:
    """Assemble ID / near-OOD / far-OOD splits for a named pairing. With `holdout_val`
    the evaluation splits are validation data carved out of train (`holdout_split`)."""
    spec = get_pairing(pairing)

    id_splits, label_names = _load_source(spec["id"], cache_dir, seed, as_ood=False)

    near_train = near_test = None
    if spec.get("near_ood"):
        near_splits, _ = _load_source(spec["near_ood"], cache_dir, seed, as_ood=True)
        near_train = near_splits.get("train")
        near_test = near_splits.get("test") or near_splits.get("validation")

    far_test = None
    if spec.get("far_ood"):
        far_list = spec["far_ood"]
        if isinstance(far_list, dict):
            far_list = [far_list]
        parts = []
        for fs in far_list:
            fsplits, _ = _load_source(fs, cache_dir, seed, as_ood=True)
            parts.append(fsplits.get("test") or fsplits.get("validation"))
        far_test = concatenate_datasets(parts) if len(parts) > 1 else parts[0]

    id_train = id_splits["train"]
    id_test = id_splits.get("test") or id_splits.get("validation")
    if holdout_val:
        held = holdout_split(TaskBundle(name=pairing, id_train=id_train, id_test=None,
                                        ood_train=near_train, near_ood_test=None,
                                        far_ood_test=None), val_size, seed)
        id_train, id_test, near_train = held.id_train, held.id_test, held.ood_train
        near_test, far_test = held.near_ood_test, None

    if smoke:
        id_train = _maybe_subsample(id_train, smoke_size, seed)
        id_test = _maybe_subsample(id_test, smoke_size, seed)
        near_train = _maybe_subsample(near_train, smoke_size, seed) if near_train is not None else None
        near_test = _maybe_subsample(near_test, smoke_size, seed) if near_test is not None else None
        far_test = _maybe_subsample(far_test, smoke_size, seed) if far_test is not None else None
    elif max_test is not None:
        id_test = _maybe_subsample(id_test, max_test, seed)
        near_test = _maybe_subsample(near_test, max_test, seed) if near_test is not None else None
        far_test = _maybe_subsample(far_test, max_test, seed) if far_test is not None else None

    bundle = TaskBundle(
        name=pairing,
        id_train=id_train,
        id_test=id_test,
        ood_train=near_train,
        near_ood_test=near_test,
        far_ood_test=far_test,
        label_names=label_names,
        meta={"pairing": spec, "seed": seed, "smoke": smoke, "holdout_val": holdout_val},
    )
    logger.info("Loaded bundle '%s': %s", pairing, bundle.summary())
    return bundle
