"""Probe candidate short-text datasets: availability, text field, #classes, length.

CPU-only, tiny slices. Grounds the ID/OOD dataset recommendation in real data
(per the dataset-prep skill's length sanity check) instead of guessing.
"""

import os
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np
from datasets import load_dataset, ClassLabel, Value

CACHE = "/home/ec2-user/SageMaker/maestro_eval/cache_dir"

TEXT_CANDIDATES = ["text", "sentence", "utt", "utterance", "query", "tweet", "content"]
LABEL_CANDIDATES = ["intent", "label", "coarse_label", "labels", "category", "scenario"]

# (name, config, split_slice, task, note)
CANDIDATES = [
    ("clinc_oos", "plus", "train[:400]", "intent", "PRIMARY; built-in OOS=id150"),
    ("banking77", None, "train[:400]", "intent", "77 fine-grained banking"),
    ("snips_built_in_intents", None, "train[:400]", "intent", "voice assistant"),
    ("tuetschek/atis", None, "train[:400]", "intent", "flight queries"),
    ("trec", None, "train[:400]", "question-type", "6 coarse / 50 fine"),
    ("glue", "sst2", "train[:400]", "sentiment", "binary movie"),
    ("rotten_tomatoes", None, "train[:400]", "sentiment", "binary movie (short)"),
    ("dair-ai/emotion", "split", "train[:400]", "emotion", "6 emotions, tweets"),
    ("financial_phrasebank", "sentences_allagree", "train[:400]", "sentiment", "finance 3-class"),
    ("tweet_eval", "emotion", "train[:400]", "emotion", "4 emotions"),
    ("tweet_eval", "sentiment", "train[:400]", "sentiment", "3-class tweets"),
    ("ag_news", None, "train[:400]", "topic", "4 news topics"),
    ("SetFit/sst5", None, "train[:400]", "sentiment", "5-class fine sentiment"),
    ("AmazonScience/massive", "en-US", "train[:400]", "intent", "60 intents (multiling avail)"),
]


def find_field(features, candidates):
    for c in candidates:
        if c in features:
            return c
    return None


def n_classes(features, label_field):
    f = features.get(label_field)
    if isinstance(f, ClassLabel):
        return f.num_classes
    return None


def probe(name, config, split, task, note):
    tag = f"{name}" + (f"/{config}" if config else "")
    for trc in (True, False):
        try:
            ds = load_dataset(name, config, split=split, cache_dir=CACHE, trust_remote_code=trc)
            break
        except Exception as e:
            err = e
    else:
        return f"{tag:34s} task={task:13s} LOAD FAILED: {str(err)[:70]}"
    feats = ds.features
    tf = find_field(feats, TEXT_CANDIDATES) or list(feats)[0]
    lf = find_field(feats, LABEL_CANDIDATES)
    nc = n_classes(feats, lf) if lf else None
    texts = [str(x) for x in ds[tf]]
    wl = np.array([len(t.split()) for t in texts])
    med, p95 = int(np.median(wl)), int(np.percentile(wl, 95))
    cols = ",".join(list(feats)[:5])
    return (f"{tag:34s} task={task:13s} text='{tf}' label='{lf}' "
            f"#cls={nc} medlen={med}w p95={p95}w | cols=[{cols}] | {note}")


if __name__ == "__main__":
    print(f"{'DATASET':34s} {'TASK':18s} fields / classes / length\n" + "-" * 130)
    for c in CANDIDATES:
        print(probe(*c))
