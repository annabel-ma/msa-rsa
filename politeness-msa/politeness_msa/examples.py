"""Worked examples for the MSA prompts.

As in the original method, examples are complete (scenario, parse, background
knowledge, program) and held out from the domain being tested:

  held-out    two published RSA programs and the MSA authors' own diving example. The RSA
              programs are copied without changes from Scontras, Tessler & Franke,
              Probabilistic Language Understanding (problang.org): Frank & Goodman's (2012)
              reference game (Chapter 1) and Goodman & Stuhlmuller's (2013) scalar
              implicature with speaker access (Chapter 2). Each example adds only the
              scenario text, the parse, a description of the code, and a `var model` wrapper
              that asks the scenario's questions.
              None involves politeness, social goals or irony.
"""
from __future__ import annotations

import random
from functools import cache
from pathlib import Path

from msa_core.examples import Example, load_example


DIR = Path(__file__).resolve().parent / "examples"
HELD_OUT = ("reference-game", "some-apples")
SETS = ("held-out",)


@cache
def _ours(name: str) -> Example:
    return Example(name, (DIR / f"{name}.txt").read_text())


def example_set(name: str, experiment: str, rng: random.Random) -> list[Example]:
    if name not in SETS:
        raise ValueError(name)
    out = [_ours(n) for n in HELD_OUT] + [load_example("e1-e2", "diving")]
    rng.shuffle(out)
    return out
