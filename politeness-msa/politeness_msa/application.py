"""Politeness as an MSA application. An item is one of the 15 or 25 conditions."""
from __future__ import annotations

import random

import pandas as pd
from msa_core.application import Application, Outcome

from . import data, examples, programs, stimuli

# Added to the authors' system prompt. Purely technical: nothing here is about politeness.
# The list of WebPPL rules covers mistakes that Qwen3.8-27B made in a first test.
EXTRA_INSTRUCTIONS = """

You may need to model what other people think or how they choose what to do. To do this, write each such person as a function that returns a distribution, using a nested call like `Infer({method: 'enumerate', model: function() {...}})` over a small set of options. Inside a nested model you can use `factor(x)` to add x to the log-probability of an option. If `dist` is a distribution, `dist.score(x)` is the log-probability of x, and `expectation(dist, f)` is the average of f.

When the evidence is something that a person said, do not use condition(...). Instead, translate it as `observe(distribution_over_what_they_could_say, 'what they said')`, as in the examples. All other evidence should use condition(...) as described above.

One more helper function is already defined for you. Call it, but do not write a definition of it: `literal_meaning({word: 'good', hearts: 4})` returns how well a word describes a feeling, between 0 and 1. It was measured by showing people how many hearts (1, 2, 3, 4, or 5) someone felt something deserved, and asking whether that person thought it was 'terrible', 'bad', 'okay', 'good', or 'amazing'.

Keep these rules of WebPPL in mind, because breaking them is the most common reason that programs fail:
- A variable can never be given a new value. Code like `var x = 0; if (a) { x = 1; }` is an error. Write `var x = a ? 1 : 0;` instead, and for longer cases write a function that returns the value from each branch.
- To draw one of several numbers with equal probability, list them, as in `uniformDraw([1, 2, 3, 4, 5])`. Do not use randomInteger for this, because randomInteger(n) starts at 0 and never returns n.
- Everything that is uncertain about the situation must be drawn inside `var model = function() {...}`, using mem(...) so that it stays the same within a situation. Functions defined above the model should depend only on their arguments. Only these may be wrapped in cache(...).
- When a function takes named arguments, use exactly the same names when you call it.
- `map(f, list)` only gives f the element. If you also need its position, use `mapIndexed(function(i, x) {...}, list)`.
- `return` must be the last thing that a function, or a branch of its final if/else, does.
"""


class Politeness(Application):
    def __init__(self, example_set: str = "held-out", description: str = "story"):
        if example_set not in examples.SETS:
            raise ValueError(f"example_set must be one of {examples.SETS}")
        if description not in stimuli.DESCRIPTIONS:
            raise ValueError(f"description must be one of {stimuli.DESCRIPTIONS}")
        self.example_set = example_set
        self.explicit = description == "explicit"

    @property
    def reasoner(self) -> str:
        return f"MSA ({self.example_set}{', explicit' if self.explicit else ''})"

    def system_prompt(self) -> str:
        return super().system_prompt().rstrip() + EXTRA_INSTRUCTIONS

    def dir_name(self, cell: dict) -> str:
        return stimuli.make(cell, 0).name

    def tag(self, cell: dict) -> str:
        return f"polite|{self.example_set}{'|explicit' if self.explicit else ''}|{self.dir_name(cell)}"

    def scenario_block(self, cell: dict, participant: int) -> str:
        return stimuli.make(cell, participant, self.explicit).block()

    def examples(self, cell: dict, participant: int):
        return examples.example_set(self.example_set, cell["experiment"], random.Random(f"{self.dir_name(cell)}|{participant}"))

    def run_program(self, cell: dict, code: str, *, seed: int, cfg) -> Outcome:
        res = programs.run(code, particles=cfg.samples or programs.PARTICLES, timeout=cfg.webppl_timeout, seed=seed)
        if not res.ok:
            return Outcome(error=res.error, program=res.program)
        try:
            answers, rescaled = programs.read_answers(res.support, res.probs, cell["experiment"])
        except ValueError as e:
            return Outcome(error=str(e), program=res.program)
        return Outcome(answers, program=res.program, notes=dict(rescaled_queries=list(rescaled)))

    def empty_notes(self) -> dict:
        return dict(rescaled_queries=[])

    def save(self, jobs, out_dir) -> None:
        rows = [dict(reasoner=self.reasoner, **j.item, query=q, participant=str(j.participant), value=v, weight=p)
                for j in jobs if j.ok for q, dist in j.outcome.answers.items() for v, p in dist.items()]
        pd.DataFrame(rows, columns=data.FIELDS).to_csv(out_dir / "samples.csv", index=False)
