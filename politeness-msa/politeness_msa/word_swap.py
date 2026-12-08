"""Does a synthesized program's answer depend on the word the speaker said?

For each working program we run the executed program (`program_run.wppl`) twice with the
same random seed: as written, and with the observed word replaced by a different one
(amazing <-> terrible, bad <-> good, okay -> amazing). If the answer is the same, the
program ignores what the speaker said and answers from its prior.

The word is replaced only where the program uses it as evidence:

  1. in a line that calls `observe(`, `condition(` or `factor(`;
  2. if there is none, wherever it is the last argument of a call (`speaker(h, g), 'bad')`
     on the closing line of an observe that spans several lines), the argument of
     `indexOf(words, 'bad')`, or compared with `==` inside a `condition(`.

Comments and the literal-meaning table are never changed. Each program is put in one of:

  identical        the answer is exactly the same
  not-in-code      the observed word does not appear anywhere it could be evidence
  negligible       the answer changes, but by less than `THRESHOLD` (total variation,
                   largest over the queries)
  changes          the answer changes by at least `THRESHOLD`
  error            one of the two runs failed

Only "changes" counts as a program that uses the word. The 0.05 threshold was chosen
after looking at the results: programs that use the word typically move by about 0.4,
and almost all of the rest by about 0.01.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from msa_core import webppl

from . import data, stimuli

SWAP = {"amazing": "terrible", "terrible": "amazing", "bad": "good", "good": "bad", "okay": "amazing"}
THRESHOLD = 0.05
SEED = 7
USES_WORD = "changes"


def swap_word(code: str, word: str) -> tuple[str, int]:
    """`code` with the observed `word` replaced where it is evidence, and how many lines changed."""
    other = SWAP[word]
    quoted = re.compile(r"(['\"])" + word + r"\1")
    last_arg = re.compile(r"(['\"])" + word + r"\1(?=\s*\))")
    index_of = re.compile(r"(indexOf\(\s*\w+\s*,\s*)(['\"])" + word + r"\2(\s*\))")
    equals = re.compile(r"(==+\s*)(['\"])" + word + r"\2")

    def skip(line: str) -> bool:
        return line.lstrip().startswith("//") or "__literal_meaning_table" in line

    def apply(rule) -> tuple[str, int]:
        lines, n = code.split("\n"), 0
        for i, line in enumerate(lines):
            if not skip(line) and (new := rule(line)) != line:
                lines[i], n = new, n + 1
        return "\n".join(lines), n

    def evidence_lines(line):
        if re.search(r"\b(observe|condition|factor)\(", line):
            return quoted.sub(lambda m: m.group(1) + other + m.group(1), line)
        return line

    def other_uses(line):
        line = last_arg.sub(lambda m: m.group(1) + other + m.group(1), line)
        line = index_of.sub(lambda m: m.group(1) + m.group(2) + other + m.group(2) + m.group(3), line)
        if "condition(" in line:
            line = equals.sub(lambda m: m.group(1) + m.group(2) + other + m.group(2), line)
        return line

    swapped, n = apply(evidence_lines)
    return (swapped, n) if n else apply(other_uses)


def _marginals(res: webppl.RunResult) -> dict:
    out: dict = defaultdict(lambda: defaultdict(float))
    for s, p in zip(res.support, res.probs):
        for k, v in s.items():
            out[k][json.dumps(v)] += p
    return out


def total_variation(a: webppl.RunResult, b: webppl.RunResult) -> float:
    """Largest total-variation distance between the two runs' answers to any query."""
    A, B = _marginals(a), _marginals(b)
    return max(0.5 * sum(abs(A[k][v] - B[k][v]) for v in set(A[k]) | set(B[k])) for k in set(A) | set(B))


def test_program(path: Path, *, timeout: float = 300) -> dict:
    cond, part = path.parent.parent.name, path.parent.name
    word = cond.split("-")[-1]
    code = path.read_text()
    row = dict(condition=cond, participant=part.removeprefix("p"), word=word)
    swapped, n = swap_word(code, word)
    if n == 0:
        return row | dict(result="not-in-code", lines_swapped=0, tv=float("nan"))
    a = webppl.run_program(code, timeout=timeout, random_seed=SEED)
    b = webppl.run_program(swapped, timeout=timeout, random_seed=SEED)
    if not (a.ok and b.ok):
        return row | dict(result="error", lines_swapped=n, tv=float("nan"))
    if (a.support, a.probs) == (b.support, b.probs):
        return row | dict(result="identical", lines_swapped=n, tv=0.0)
    tv = total_variation(a, b)
    return row | dict(result="changes" if tv >= THRESHOLD else "negligible", lines_swapped=n, tv=tv)


def test_run(run_dir: Path, *, workers: int = 8) -> pd.DataFrame:
    """Test every working program in an MSA run folder; writes and returns `word_swap.csv`."""
    progs = sorted(run_dir.glob("*/p*/program_run.wppl"))
    with ThreadPoolExecutor(workers) as ex:
        df = pd.DataFrame(list(ex.map(test_program, progs)))
    df.insert(0, "experiment", df["condition"].str.split("-").str[0])
    df.to_csv(run_dir / "word_swap.csv", index=False)
    return df


def uses_word_samples(run_dir: Path) -> pd.DataFrame:
    """The run's samples, keeping only programs whose answer depends on the word."""
    swap = pd.read_csv(run_dir / "word_swap.csv", dtype={"participant": str})
    keep = set(swap.loc[swap["result"] == USES_WORD, ["condition", "participant"]].itertuples(index=False, name=None))
    samples = data.read_samples([run_dir / "samples.csv"])
    name = {tuple(c[k] for k in data.CELL): stimuli.make(c, 0).name for e in data.EXPERIMENTS for c in data.cells(e)}
    cond = [name[t] for t in samples[data.CELL].itertuples(index=False, name=None)]
    mask = [(c, p) in keep for c, p in zip(cond, samples["participant"])]
    out = samples[mask].copy()
    out["reasoner"] = out["reasoner"].str.replace(r"\)$", ", uses word)", regex=True)
    return out
