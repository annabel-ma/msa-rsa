"""Hand-crafted ("gold") probabilistic models, the paper's symbolic baseline for Exp. 1-2.

The authors' gold models are not in the release. We build each sport's model
from the background knowledge in the authors' own worked example program for
that sport (`example-scenarios/e1-e2/<sport>.txt`, everything above
`// CONDITIONS`), then add conditions and queries generated from the vignette.

We use the examples rather than the written sport descriptions because they
reproduce the authors' gold model. The paper plots that model's mean answer to
every question (Fig. 12, x-axis); read off the figure, those values are within
about 1-2 points (of 100) of ours for every sport and question type. An earlier
version of this file, written from the sport descriptions, was off by up to 10.

The example code has a quirk that we keep on purpose. It means effort
(tug-of-war, canoe) and shooting accuracy (biathlon) to depend on the athlete's
intrinsic strength, but looks strength up as `intrinsic_strength(athlete)`
instead of `intrinsic_strength({athlete: athlete})`. WebPPL's `mem` treats that
as a different call, so it returns a separate random draw per athlete: effort is
consistent for an athlete across matches but unrelated to their actual strength
(correlation about 0; 0.36-0.57 with the call repaired). The paper's plotted
values match the code as written, not the repaired version (off by up to 7.5).

Conditions and queries are produced deterministically from the templated
vignette sentences, so this baseline involves no LM. Query outputs follow the
examples' conventions (rank out of 100 athletes, 0-100% effort/accuracy,
P(team 2 wins) for predictions).
"""
from __future__ import annotations

import re
from functools import cache

from . import paths
from .stimuli import ORDINALS, Scenario, parse_match

_EXAMPLE_SET = "e1-e2"
# What each example calls a match, and its function for effort / shooting accuracy in one.
_MATCH_KEY = {"tug-of-war": "match", "canoe-racing": "race", "biathlon": "round"}
_TEMPORAL_FN = {
    "tug-of-war": "effort_level_in_match",
    "canoe-racing": "effort_level_in_race",
    "biathlon": "accuracy_at_shooting_in_round",
}


@cache
def background_code(sport: str) -> str:
    """The background-knowledge part of the authors' example program for `sport`."""
    text = (paths.EXAMPLE_SCENARIOS / _EXAMPLE_SET / f"{sport}.txt").read_text()
    start = text.index("var model = function() {")
    code = text[start:text.index("// CONDITIONS", start)]
    for fn in ("intrinsic_strength_rank", "beat", "lost", "who_would_win_by_how_much", _TEMPORAL_FN[sport]):
        if not re.search(rf"var {fn} = ", code):
            raise ValueError(f"{sport} example has no {fn}")
    return code


def _js_team(names: list[str]) -> str:
    return "[" + ", ".join(f"'{n}'" for n in names) + "]"


def _query_expr(text: str, sport: str, next_match: int) -> str:
    t, key = text.lower(), _MATCH_KEY[sport]
    if "who would win" in t:
        m = re.search(r"between (.+?) \(team 1\) and (.+?) \(team 2\)", t)
        if not m:
            raise ValueError(f"Cannot parse teams in: {text}")
        split = lambda s: [n.strip() for n in re.split(r",\s*|\s+and\s+", s) if n.strip()]
        return (f"who_would_win_by_how_much({{team1: {_js_team(split(m.group(1)))}, "
                f"team2: {_js_team(split(m.group(2)))}, {key}: {next_match}}})")
    name = re.search(r"think (\w+) (?:ranks|put|was)", t).group(1)
    if "intrinsic strength" in t:
        return f"intrinsic_strength_rank({{athlete: '{name}', out_of_n_athletes: 100}})"
    k = ORDINALS[re.search(r"in(?:to)? the (\w+) (?:match|race|round)", t).group(1)]
    return f"{_TEMPORAL_FN[sport]}({{athlete: '{name}', {key}: {k}}})"


def gold_model(s: Scenario) -> str:
    if s.sport not in _MATCH_KEY:
        raise ValueError(f"No gold model for {s.sport}")
    key = _MATCH_KEY[s.sport]
    conds, last = [], 0
    for sentence in s.conditions:
        m = parse_match(sentence)
        if not m:
            raise ValueError(f"{s.name}: gold model only handles match results, not {sentence!r}")
        last = max(last, m.index)
        fn = "beat" if m.team1_won else "lost"
        conds.append(f"    // {sentence}\n"
                     f"    condition({fn}({{team1: {_js_team(m.team1)}, team2: {_js_team(m.team2)}, {key}: {m.index}}}))")
    queries = [f"        // {q.line}\n        query{q.index}: {_query_expr(q.text, s.sport, last + offset)}"
               for offset, q in enumerate(s.queries, start=1)]
    return (
        background_code(s.sport)
        + "// CONDITIONS\n" + "\n".join(conds)
        + "\n\n    return {\n" + ",\n".join(queries) + "\n    }\n};\n"
        + "var posterior = Infer({model: model, method: 'rejection', samples: 1000});\n"
    )


def run_gold(scenarios: list[Scenario], *, n_participants: int = 10, samples: int = 1000,
             timeout: float = 900, workers: int = 4, out_dir, log=print) -> list[dict]:
    """10 simulated participants per vignette = 10 independent rejection-sampling runs."""
    from concurrent.futures import ThreadPoolExecutor

    from . import programs, results

    jobs = [(s, p) for s in scenarios for p in range(n_participants)]

    def run(job):
        s, p = job
        res = programs.run_model(gold_model(s), samples=samples, timeout=timeout, random_seed=1000 + p)
        return s, p, res

    rows, failures = [], 0
    with ThreadPoolExecutor(workers) as pool:
        for s, p, res in pool.map(run, jobs):
            d = out_dir / s.name
            d.mkdir(parents=True, exist_ok=True)
            if p == 0:
                (d / "model.wppl").write_text(gold_model(s))
            if not res.ok:
                failures += 1
                (d / f"p{p}.error.txt").write_text(res.error or "")
                continue
            marg = programs.marginals(res)
            rows += results.rows_for("Hand-crafted", s, p, {qi: (m["values"], m["weights"]) for qi, m in marg.items()})
    results.write_rows(rows, out_dir / "samples.csv")
    log(f"[gold] {len(jobs) - failures}/{len(jobs)} runs succeeded -> {out_dir}")
    return rows
