"""calib.models — temperature/value-head wrappers and embedding extraction."""

from calib.models.wrappers import (
    CausalTempValueHead,
    Seq2SeqTempValueHead,
    detect_family,
    load_temp_value_model,
)
from calib.models.embeddings import extract_embeddings
from calib.models.temp_head import (
    PerSampleTemperatureLogitsProcessor,
    build_temperature_head,
    masked_mean,
    resolve_hidden_size,
)

__all__ = [
    "CausalTempValueHead",
    "Seq2SeqTempValueHead",
    "detect_family",
    "load_temp_value_model",
    "extract_embeddings",
    "PerSampleTemperatureLogitsProcessor",
    "build_temperature_head",
    "masked_mean",
    "resolve_hidden_size",
]
