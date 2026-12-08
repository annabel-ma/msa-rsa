"""The Model Olympics as an MSA application: the paper's own experiments."""
from __future__ import annotations

import random

from msa_core.application import Application, Outcome

from . import examples, programs, results
from .stimuli import Scenario


class ModelOlympics(Application):
    # As in our replication runs so far, the program-writing stage gets no system prompt.
    system_prompt_in_model_stage = False

    def tag(self, s: Scenario) -> str:
        return f"{s.experiment}|{s.name}"

    def dir_name(self, s: Scenario) -> str:
        return s.name

    def scenario_block(self, s: Scenario, participant: int) -> str:
        return s.block()

    def examples(self, s: Scenario, participant: int):
        return examples.held_out_examples(s.sport, s.experiment, random.Random(f"{s.name}|{participant}"))

    def run_program(self, s: Scenario, code: str, *, seed: int, cfg) -> Outcome:
        samples = cfg.samples or (500 if s.experiment == "e3" else 1000)
        res = programs.run_model(code, samples=samples, timeout=cfg.webppl_timeout, random_seed=seed)
        if not res.ok:
            return Outcome(error=res.error, program=res.program)
        try:
            answers = programs.marginals(res)
        except ValueError as e:
            return Outcome(error=str(e), program=res.program)
        missing = {q.index for q in s.queries} - answers.keys()
        if missing:
            return Outcome(error=f"missing queries {sorted(missing)}", program=res.program)
        return Outcome(answers, program=res.program,
                       notes=dict(rescaled_queries=sorted(qi for qi, m in answers.items() if m["rescaled"])))

    def empty_notes(self) -> dict:
        return dict(rescaled_queries=[])

    def save(self, jobs, out_dir) -> None:
        rows = []
        for j in jobs:
            if j.ok:
                rows += results.rows_for("MSA", j.item, j.participant,
                                         {qi: (m["values"], m["weights"]) for qi, m in j.outcome.answers.items()})
        results.write_rows(rows, out_dir / "samples.csv")
