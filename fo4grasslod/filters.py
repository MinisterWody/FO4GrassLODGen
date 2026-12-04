from __future__ import annotations

import json
import os

# User-audited GRAS families that should not receive grass LOD proxies by default.
# Match on the Data-relative model path / filename; intentionally do not
# include generic "rubble" because some rubble/rock grass models are retained.
# "phalt" intentionally catches the Grassphalt family requested for exclusion; "trash"
# the litter grass of Nuka-World (DLC04TrashGrass01-04).
DEFAULT_BYPASS_MODEL_TOKENS = ("mud", "debris", "rock", "rubble", "phalt", "kelp", "trash")
_ENV_NAME = "FO4GRASSLOD_SKIP_GENERATION"


def _normalize_tokens(tokens) -> tuple[str, ...]:
    out = []
    seen = set()
    for value in tokens:
        token = str(value).strip().lower()
        if token and token not in seen:
            seen.add(token)
            out.append(token)
    return tuple(out)


def _initial_tokens() -> tuple[str, ...]:
    raw = os.environ.get(_ENV_NAME)
    if raw is None:
        return DEFAULT_BYPASS_MODEL_TOKENS
    try:
        values = json.loads(raw)
    except Exception:
        values = raw.split(",")
    if not isinstance(values, (list, tuple)):
        values = []
    return _normalize_tokens(values)


BYPASS_MODEL_TOKENS = _initial_tokens()


def configure_bypass_model_tokens(tokens) -> tuple[str, ...]:
    """Set the model-path skip keywords for this process and spawned workers."""
    global BYPASS_MODEL_TOKENS
    BYPASS_MODEL_TOKENS = _normalize_tokens(tokens)
    os.environ[_ENV_NAME] = json.dumps(BYPASS_MODEL_TOKENS)
    return BYPASS_MODEL_TOKENS


def bypass_model(model_path: str) -> bool:
    p = model_path.replace("/", "\\").lower()
    return any(token in p for token in BYPASS_MODEL_TOKENS)
