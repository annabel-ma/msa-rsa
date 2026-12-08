"""The Model Synthesis Architecture, as described in the paper's supplement.

What is being modelled (scenarios, worked examples, how programs are run and read) comes
from an `Application`. For each of its items and each simulated participant (paper: N = 10):

  (a) Parse       1 sample at T=0.2 -> condition()/query expressions
  (b,c) Background 8 samples at T=0.5 -> natural-language background knowledge +
                  concept dependency graph; each scored 0-10 by the LM, best kept
  (d) Model       sample at T=0.2 -> a WebPPL program. The score is just "does it
                  run and return every query", so we resample until one does
                  (up to max_model_attempts). With `repair`, the LM is also shown
                  what was wrong with its last program
  (e) Inference   run by the application (paper: rejection sampling)

Each stage is sent to the LM as one batch covering every (item, participant) job, which is what keeps local vLLM inference fast.
"""
from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import prompts, webppl
from .application import Application, Outcome
from .llm import CachedBackend, Request, extract_block, extract_rating

PARSE_TAGS = ("<START_LANGUAGE_TO_WEBPPL_CODE>", "<END_LANGUAGE_TO_WEBPPL_CODE>")
SCRATCH_TAGS = ("<START_SCRATCHPAD>", "<END_SCRATCHPAD>")
MODEL_TAGS = ("<START_WEBPPL_MODEL>", "<END_WEBPPL_MODEL>")


@dataclass
class MSAConfig:
    n_participants: int = 10
    k_parse: int = 1
    k_background: int = 8
    max_model_attempts: int = 5
    temp_parse: float = 0.2
    temp_background: float = 0.5
    temp_model: float = 0.2
    temp_score: float = 0.0
    repair: bool = False  # show the LM its last program and the error when resampling (not in the paper)
    samples: int | None = None  # inference samples; None -> the application's default
    webppl_timeout: float = 900
    webppl_workers: int = max(1, (os.cpu_count() or 2) - 1)


@dataclass
class Job:
    item: Any
    participant: int
    tag: str
    scenario: str  # the <START_SCENARIO> block
    examples: list
    parse: str | None = None
    parse_candidates: list = field(default_factory=list)
    backgrounds: list = field(default_factory=list)  # [(scratchpad|None, score|None, raw)]
    background: str | None = None
    model_code: str | None = None
    attempts: list = field(default_factory=list)  # [(code, error)]
    last_error: str = ""
    outcome: Outcome | None = None  # set once a program has answered every question

    @property
    def ok(self) -> bool:
        return self.outcome is not None


def _stable_int(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


def run_msa(app: Application, items: list, llm: CachedBackend, cfg: MSAConfig, out_dir: Path, log=print) -> list[Job]:
    system = app.system_prompt()
    jobs = [
        Job(it, p, f"{app.tag(it)}|p{p}", app.scenario_block(it, p), app.examples(it, p))
        for it in items
        for p in range(cfg.n_participants)
    ]
    log(f"[msa] {len(jobs)} jobs ({len(items)} items x {cfg.n_participants} participants) on {llm.name}")

    # (a) Parse -------------------------------------------------------------
    reqs = [
        Request(prompts.parse_prompt(j.examples, j.scenario), system=system, temperature=cfg.temp_parse,
                max_tokens=2048, sample_id=f"{j.tag}|parse{k}")
        for j in jobs for k in range(cfg.k_parse)
    ]
    outs = llm.generate(reqs)
    for i, j in enumerate(jobs):
        j.parse_candidates = [extract_block(o, *PARSE_TAGS) for o in outs[i * cfg.k_parse:(i + 1) * cfg.k_parse]]
    if cfg.k_parse > 1:
        flat = [(j, c) for j in jobs for c in j.parse_candidates if c]
        scores = llm.generate([Request(prompts.score_parse_prompt(c), temperature=cfg.temp_score, max_tokens=512,
                                       sample_id=f"{j.tag}|score-parse|{_stable_int(c)}") for j, c in flat])
        best: dict[int, tuple[float, str]] = {}
        for (j, c), sc in zip(flat, scores):
            r = extract_rating(sc) or -1
            if id(j) not in best or r > best[id(j)][0]:
                best[id(j)] = (r, c)
        for j in jobs:
            j.parse = best.get(id(j), (None, None))[1]
    else:
        for j in jobs:
            j.parse = j.parse_candidates[0]
    jobs_ok = [j for j in jobs if j.parse]
    log(f"[msa] parse: {len(jobs_ok)}/{len(jobs)} have a parse block")

    # (b, c) Background knowledge + dependency graph -------------------------
    reqs = [
        Request(prompts.background_prompt(j.examples, j.scenario, j.parse), system=system,
                temperature=cfg.temp_background, max_tokens=3072, sample_id=f"{j.tag}|bg{k}")
        for j in jobs_ok for k in range(cfg.k_background)
    ]
    outs = llm.generate(reqs)
    score_reqs, score_idx = [], []
    for i, j in enumerate(jobs_ok):
        for k in range(cfg.k_background):
            raw = outs[i * cfg.k_background + k]
            block = extract_block(raw, *SCRATCH_TAGS)
            j.backgrounds.append([block, None, raw])
            if block:
                score_reqs.append(Request(prompts.score_background_prompt(j.scenario, block),
                                          temperature=cfg.temp_score, max_tokens=512, sample_id=f"{j.tag}|score-bg{k}"))
                score_idx.append((j, k))
    for (j, k), sc in zip(score_idx, llm.generate(score_reqs)):
        j.backgrounds[k][1] = extract_rating(sc)
    for j in jobs_ok:
        cands = [(b[1] if b[1] is not None else -1, k) for k, b in enumerate(j.backgrounds) if b[0]]
        if cands:
            best_k = min(cands, key=lambda t: (-t[0], t[1]))[1]  # highest score, earliest on ties
            j.background = j.backgrounds[best_k][0]
    jobs_ok = [j for j in jobs_ok if j.background]
    log(f"[msa] background: {len(jobs_ok)} jobs have a scored background")

    # (d, e) Model synthesis + inference, resampling until the program runs ----
    model_system = system if app.system_prompt_in_model_stage else None
    pending = list(jobs_ok)
    for attempt in range(cfg.max_model_attempts):
        if not pending:
            break
        reqs = []
        for j in pending:
            prompt = prompts.model_prompt(j.examples, j.scenario, j.parse, j.background)
            if cfg.repair and j.attempts and j.attempts[-1][0]:
                prompt = prompts.repair_prompt(prompt, j.attempts[-1][0], j.last_error)
            reqs.append(Request(prompt, system=model_system, temperature=cfg.temp_model, max_tokens=6144,
                                sample_id=f"{j.tag}|model{attempt}"))
        codes = llm.generate(reqs)

        def run(pair):
            j, raw = pair
            code = extract_block(raw, *MODEL_TAGS)
            if not code:
                return j, None, Outcome(error="no <START_WEBPPL_MODEL> block")
            return j, code, app.run_program(j.item, code, seed=_stable_int(f"{j.tag}|{attempt}") % (2**31), cfg=cfg)

        with ThreadPoolExecutor(cfg.webppl_workers) as pool:
            finished = list(pool.map(run, zip(pending, codes)))
        still = []
        for j, code, res in finished:
            if res.ok:
                j.model_code, j.outcome = code, res
            else:
                j.attempts.append((code, res.error))
                j.last_error = webppl.error_summary(res.error, res.program)
                still.append(j)
        log(f"[msa] model attempt {attempt + 1}: {len(pending) - len(still)}/{len(pending)} ran")
        pending = still

    _save(app, jobs, llm.name, cfg, out_dir)
    log(f"[msa] done: {sum(j.ok for j in jobs)}/{len(jobs)} participants have posteriors -> {out_dir}")
    return jobs


def _save(app: Application, jobs: list[Job], model_name: str, cfg: MSAConfig, out_dir: Path):
    summary = []
    for j in jobs:
        name = app.dir_name(j.item)
        d = out_dir / name / f"p{j.participant}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "examples.txt").write_text("\n".join(e.name for e in j.examples))
        if j.parse:
            (d / "parse.txt").write_text(j.parse)
        for k, (block, score, raw) in enumerate(j.backgrounds):
            (d / f"background_{k}.txt").write_text(f"# score: {score}\n{block or raw}")
        if j.background:
            (d / "background_best.txt").write_text(j.background)
        for a, (code, err) in enumerate(j.attempts):
            (d / f"failed_model_{a}.wppl").write_text(f"/* ERROR:\n{err}\n*/\n{code or ''}")
        if j.ok:
            (d / "model.wppl").write_text(j.model_code)
            (d / "program_run.wppl").write_text(j.outcome.program)
        summary.append(dict(
            scenario=name, participant=j.participant, ok=j.ok,
            failed_attempts=len(j.attempts), background_scores=[b[1] for b in j.backgrounds],
            **(j.outcome.notes if j.ok else app.empty_notes()),
        ))
    app.save(jobs, out_dir)
    (out_dir / "summary.json").write_text(json.dumps(dict(model=model_name, config=cfg.__dict__, jobs=summary), indent=2))
