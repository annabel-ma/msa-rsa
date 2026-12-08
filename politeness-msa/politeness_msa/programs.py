"""Run synthesized politeness programs and read their answers.

Three things differ from the Model Olympics:

* Evidence about what someone said is scored with `observe`, and inference is
  sequential Monte Carlo rather than rejection sampling. With rejection, a program
  in which an utterance is very unlikely (a mean speaker saying "amazing", say) would
  time out and be resampled until one found the utterance likely. That would select
  for programs that explain exactly the conditions we care about.
* `cache` is run as `mem`. `cache` shares results between simulated situations, so if a
  program caches something that depends on an uncertain quantity, every situation silently
  reuses the first one's value. `mem` remembers within a situation only. For functions
  that depend on nothing but their arguments the two give the same answers.
* Programs get one more helper, `literal_meaning`, with the meanings people gave in
  Yoon et al.'s Exp. 1, so every model uses the same word meanings.
"""
from __future__ import annotations

import json
import re

from msa_core import webppl

from . import data

PARTICLES = 2000


def literal_meaning_code() -> str:
    table = {w: [round(float(p), 4) for p in row] for w, row in zip(data.WORDS, data.literal_meaning())}
    return (f"var __literal_meaning_table = {json.dumps(table)};\n"
            "var literal_meaning = function({word, hearts}) {\n"
            "  return __literal_meaning_table[word][hearts - 1];\n};")


def _keys(body: str) -> set[str]:
    """Top-level keys of the inside of an object literal or destructured parameter list."""
    parts, depth, cur = [], 0, ""
    for c in body:
        depth += (c in "([{") - (c in ")]}")
        if c == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += c
    return {k for p in [*parts, cur] if (k := p.split(":")[0].strip().strip("'\""))}


def mismatched_arguments(code: str) -> str | None:
    """Calls like f({goal: 'nice'}) to a function defined with f({goal_name}).

    WebPPL runs these with the missing argument undefined, which usually makes a
    comparison false everywhere and an answer 0, without any error.
    """
    code = re.sub(r"//[^\n]*", "", code)
    defs = {m[1]: _keys(m[2]) for m in re.finditer(r"\bvar\s+(\w+)\s*=\s*(?:(?:mem|cache)\s*\(\s*)?function\s*\w*\s*\(\s*\{([^{}]*)\}\s*\)", code)}
    for name, wanted in defs.items():
        for m in re.finditer(rf"(?<![\w.]){name}\s*\(\s*\{{", code):
            depth, i = 1, m.end()
            while i < len(code) and depth:
                depth += (code[i] == "{") - (code[i] == "}")
                i += 1
            given = _keys(code[m.end(): i - 1])
            if given - wanted and wanted - given:
                return (f"{name} is defined with the named arguments {sorted(wanted)}, but is called with {sorted(given)}. "
                        "The names must be the same, or the argument will be undefined.")
    return None


def run(code: str, *, particles: int = PARTICLES, timeout: float = 300, seed: int | None = None) -> webppl.RunResult:
    code = re.sub(r"^\s*```.*$", "", code, flags=re.M)  # stray markdown fences
    if problem := mismatched_arguments(code):
        return webppl.RunResult(False, error=problem, program=code)
    code = re.sub(r"\bcache\s*\(", "mem(", code)
    return webppl.run_model(code, samples=particles, method="SMC", helpers=literal_meaning_code(),
                            timeout=timeout, random_seed=seed)


def read_answers(support: list, probs: list, experiment: str) -> tuple[dict, tuple[str, ...]]:
    """Per-query distributions from a joint posterior, checked against the response scale.

    Hearts must lie in 1-5. Goal ratings must lie in 0-1 (true and false count as 1
    and 0); a query answered on a 0-100 scale is divided by 100 and reported.
    """
    names, out, rescaled = data.queries(experiment), {}, []
    for i, name in enumerate(names, 1):
        pairs = []
        for s, p in zip(support, probs):
            v = s.get(f"query{i}") if isinstance(s, dict) else None
            if isinstance(v, bool) and experiment == "goal":
                v = float(v)
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                raise ValueError(f"query{i} is missing or not a number")
            pairs.append((float(v), p))
        lo, hi = min(v for v, _ in pairs), max(v for v, _ in pairs)
        if experiment == "state":
            if lo < 1 - 1e-6 or hi > 5 + 1e-6:
                raise ValueError(f"query{i} must be between 1 and 5 hearts, got {lo:g} to {hi:g}")
        elif lo < -1e-6 or hi > 100 + 1e-6:
            raise ValueError(f"query{i} must be between 0 and 1, got {lo:g} to {hi:g}")
        elif hi > 1 + 1e-6:
            pairs = [(v / 100, p) for v, p in pairs]
            rescaled.append(name)
        dist: dict[float, float] = {}
        for v, p in pairs:
            dist[round(v, 2)] = dist.get(round(v, 2), 0.0) + p
        total = sum(dist.values())
        out[name] = {v: p / total for v, p in sorted(dist.items())}
    return out, tuple(rescaled)
