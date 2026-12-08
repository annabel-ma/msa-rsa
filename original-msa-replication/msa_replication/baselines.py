"""LM-only baselines: LM-Direct and LM-CoT.

Uses the authors' template (`lm-only-baseline-prompts/lm-only-baseline-prompt`).
Each simulated participant is one generation at temperature 1.0 that gives 5
answers (0-100) for each of the 8 questions as JSON. Those 5 answers play the
role of a person's 5 slider clicks. The paper simulates 10 participants per
vignette.

The template's placeholders for experiment instructions and rating scales are
filled from `resources/lm-baseline/` (our reconstruction; see the README there).
"""
from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path

from msa_core import lm_only
from msa_core.llm import CachedBackend, Request
from msa_core.sampling import sample_until_parsed

from . import paths, results
from .stimuli import Scenario

_WALKTHROUGH_TAG = {"tug-of-war": "TUG-OF-WAR", "canoe-racing": "CANOE-RACING", "biathlon": "BIATHALON"}
_COMMENTARY_NOTE = (
    "\nSome tournaments also include commentary written by other people who watched the matches. "
    "Take this commentary into account when answering.\n"
)


@cache
def _scales() -> dict:
    return json.loads((paths.OUR_RESOURCES / "lm-baseline" / "scales.json").read_text())


def walkthrough_background(sport: str) -> str:
    """Exp. 1 participants read a fuller sport description before the vignettes."""
    text = (paths.HUMAN_EXPERIMENT / "e1" / "initial-sport-walkthrough-backgrounds.txt").read_text()
    tag = f"<{_WALKTHROUGH_TAG[sport]}>"
    parts = text.split(tag)
    return parts[1].strip() if len(parts) >= 3 else ""


def _scale_block(s: Scenario) -> str:
    kinds = []
    for q in s.queries:
        k = q.qtype
        if k == "temporal":
            k = "accuracy" if "accura" in q.text.lower() else "effort"
        if k not in kinds:
            kinds.append(k)
    return "\n\n".join(f"***\n\n{_scales()[k]}\n***" for k in kinds)


def build_prompt(s: Scenario, cot: bool) -> str:
    if len(s.queries) != 8:
        raise ValueError(f"{s.name}: template expects 8 queries, got {len(s.queries)}")
    instructions = (paths.OUR_RESOURCES / "lm-baseline" / "instructions.txt").read_text().strip()
    instructions = instructions.replace("{COMMENTARY_NOTE}", _COMMENTARY_NOTE if s.experiment == "e3" else "")
    return lm_only.fill(
        instructions=instructions,
        domain=walkthrough_background(s.sport) if s.experiment == "e1" else "",
        scales=_scale_block(s),
        scenario="\n".join(["BACKGROUND", s.background, "", "CONDITIONS", *s.conditions]),
        questions="\n".join(q.line for q in s.queries),
        cot=cot,
    )


# A query key as models actually write it: "query1", "Query 1", "query_1", 'Q1', ...
_QKEY = re.compile(r"^\s*(?:query|q)[\s_]*(\d+)\s*$", re.I)
# The same key followed by a list of numbers, anywhere in free text: `Query 3: [40, 50, 60]`.
_QLIST = re.compile(r"[\"']?\b(?:query|q)[\s_]*(\d+)[\"']?\s*:\s*\[([^\[\]]*)\]", re.I)


def _numbers(vals) -> list[float] | None:
    try:
        out = [min(max(float(str(v).strip().rstrip("%")), 0.0), 100.0) for v in vals]
    except (TypeError, ValueError):
        return None
    return out[:5] or None


def parse_response(text: str, n_queries: int) -> dict[int, list[float]] | None:
    """Return {query_index: [up to 5 values]} from a model's answer.

    The template asks for `{"query1": [...], ..., "query8": [...]}`, but models vary the
    keys ("Query 1"), drop the braces (`Query 1: [...]` lines), or answer each question
    in its own object. We first look for one JSON object holding every query (the last
    such object wins); failing that, we take the last `query N: [...]` list given for
    each N anywhere in the text.
    """
    for raw in reversed(re.findall(r"\{[^{}]*\}", text, flags=re.S)):
        data = None
        for attempt in (raw, raw.replace("'", '"')):
            try:
                data = json.loads(re.sub(r",\s*\}", "}", attempt))
                break
            except json.JSONDecodeError:
                pass
        if not isinstance(data, dict):
            continue
        out = {}
        for k, vals in data.items():
            m = _QKEY.match(str(k))
            if m and isinstance(vals, list) and (nums := _numbers(vals)):
                out[int(m.group(1))] = nums
        if all(i in out for i in range(1, n_queries + 1)):
            return {i: out[i] for i in range(1, n_queries + 1)}

    last: dict[int, list[float]] = {}
    for m in _QLIST.finditer(text):
        nums = _numbers([v for v in m.group(2).split(",") if v.strip()])
        if nums:
            last[int(m.group(1))] = nums
    if all(i in last for i in range(1, n_queries + 1)):
        return {i: last[i] for i in range(1, n_queries + 1)}
    return None


DIRECT_PREFILL = '{"query1": ['
DIRECT_MAX_TOKENS = 1024
COT_MAX_TOKENS = 12000


def run_baseline(scenarios: list[Scenario], llm: CachedBackend, *, cot: bool, n_participants: int = 10,
                 temperature: float = 1.0, max_attempts: int = 5, out_dir: Path, log=print) -> list[dict]:
    reasoner = "LM-CoT" if cot else "LM-Direct"
    # Chain-of-thought needs room to finish reasoning before the JSON answer.
    max_tokens = COT_MAX_TOKENS if cot else DIRECT_MAX_TOKENS
    # Direct: the reply is forced to begin with the JSON answer, so the model answers in a single
    # feedforward pass instead of reasoning first (Qwen3.8 reasons in its visible reply even with
    # thinking off, and would otherwise never reach the answer).
    prefill = None if cot else DIRECT_PREFILL
    by_name = {s.name: s for s in scenarios}
    prompts_by_name = {s.name: build_prompt(s, cot) for s in scenarios}
    jobs = [(s.name, p) for s in scenarios for p in range(n_participants)]

    def request(job, attempt):
        s = by_name[job[0]]
        return Request(prompts_by_name[s.name], temperature=temperature, max_tokens=max_tokens, prefill=prefill,
                       sample_id=f"{reasoner}|{s.experiment}|{s.name}|p{job[1]}|a{attempt}")

    got, last_failure = sample_until_parsed(
        llm, jobs, request, lambda job, text: parse_response(text, len(by_name[job[0]].queries)),
        max_attempts=max_attempts, label=reasoner, log=log)

    rows = []
    for (name, p), (parsed, text) in sorted(got.items()):
        s = by_name[name]
        d = out_dir / name
        d.mkdir(parents=True, exist_ok=True)
        (d / f"p{p}.txt").write_text(text)
        rows += results.rows_for(reasoner, s, p, {qi: (v, [1.0] * len(v)) for qi, v in parsed.items()})
    for (name, p), text in sorted(last_failure.items()):
        d = out_dir / name
        d.mkdir(parents=True, exist_ok=True)
        (d / f"p{p}.unparsed.txt").write_text(text)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "prompt_example.txt").write_text(next(iter(prompts_by_name.values())))
    results.write_rows(rows, out_dir / "samples.csv")
    log(f"[{reasoner}] {len(got)}/{len(jobs)} participants parsed -> {out_dir}")
    return rows
