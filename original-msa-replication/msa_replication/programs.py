"""Run programs for the Model Olympics questions and read answers on the 0-100 scale."""
from __future__ import annotations

import re

from msa_core.webppl import RunResult, run_model

__all__ = ["RunResult", "run_model", "to_response_scale", "marginals"]


# --- Turning a joint posterior into per-query samples on the 0-100 scale ----

def to_response_scale(values: list) -> tuple[list[float], bool]:
    """Map raw query values onto the 0-100 response scale used for people.

    The example programs return effort/accuracy in 0-100, strength rank as a
    count out of 99 other athletes, and `who_would_win_by_how_much` as
    P(team 2 wins) in [0, 1]. Some generated programs return fractions for
    effort too, so any query whose values all lie in [0, 1] is scaled by 100.
    The paper does not say how it handled this; we report which queries were
    rescaled.
    """
    vals = [float(v) if not isinstance(v, bool) else float(v) for v in values]
    if vals and all(0.0 <= v <= 1.0 for v in vals):
        return [v * 100 for v in vals], True
    return [min(max(v, 0.0), 100.0) for v in vals], False


def marginals(result: RunResult) -> dict[int, dict]:
    """{query_index: {"values": [...], "weights": [...], "rescaled": bool}}"""
    out: dict[int, dict] = {}
    if not result.ok or not result.support:
        return out
    first = result.support[0]
    if not isinstance(first, dict):
        raise ValueError("Model must return a dict of queries")
    for key in first:
        m = re.fullmatch(r"query_?(\d+)", key)
        if not m:
            continue
        raw = [s.get(key) for s in result.support]
        keep = [(v, p) for v, p in zip(raw, result.probs) if isinstance(v, (int, float, bool))]
        if not keep:
            continue
        vals, rescaled = to_response_scale([v for v, _ in keep])
        out[int(m.group(1))] = {"values": vals, "weights": [p for _, p in keep], "rescaled": rescaled}
    return out
