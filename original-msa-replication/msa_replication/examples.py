"""Which of the authors' worked examples each vignette is shown.

Examples are held out by sport: a tug-of-war vignette gets the canoe and biathlon
examples plus the sport-agnostic ones (diving, plus exam in Exp. 1–2), shuffled for
each simulated participant.
"""
from __future__ import annotations

import random

from msa_core.examples import Example, load_example

SPORT_EXAMPLE_FILES = ("tug-of-war", "canoe-racing", "biathlon")
GENERAL_EXAMPLE_FILES = {"e1-e2": ("diving", "exam"), "e3": ("diving",)}


def example_set_for(experiment: str) -> str:
    return "e3" if experiment == "e3" else "e1-e2"


def held_out_examples(sport: str, experiment: str, rng: random.Random) -> list[Example]:
    ex_set = example_set_for(experiment)
    names = [s for s in SPORT_EXAMPLE_FILES if s != sport] + list(GENERAL_EXAMPLE_FILES[ex_set])
    rng.shuffle(names)
    return [load_example(ex_set, n) for n in names]
