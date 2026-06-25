"""calib.data.ood_pairings — resolve the ID<->near/far OOD pairing config.

Both training (to set is_ood) and evaluation (to score detection) read the SAME
file so the protocol can't silently drift between the two.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

try:
    import yaml
except Exception:  # pragma: no cover
    yaml = None

# Default location; overridable.
_DEFAULT = Path(__file__).resolve().parents[2] / "configs" / "ood_pairings.yaml"


def load_pairings(path: str | None = None) -> Dict[str, Any]:
    p = Path(path) if path else _DEFAULT
    if not p.exists():
        raise FileNotFoundError(
            f"OOD pairings file not found: {p}. This is required; never guess pairings."
        )
    if yaml is None:
        raise RuntimeError("PyYAML required to read ood_pairings.yaml")
    return yaml.safe_load(p.read_text())


def get_pairing(name: str, path: str | None = None) -> Dict[str, Any]:
    pairings = load_pairings(path)
    if name not in pairings:
        raise KeyError(
            f"No OOD pairing named '{name}'. Known: "
            f"{[k for k in pairings if isinstance(pairings[k], dict)]}"
        )
    return pairings[name]


def pairing_names(path: str | None = None) -> list[str]:
    pairings = load_pairings(path)
    return [k for k, v in pairings.items() if isinstance(v, dict) and "id" in v]
