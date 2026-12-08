"""A stand-in for the language model, to test every command without a GPU.

It answers the MSA stages with a minimal well-formed program for the scenario in the
prompt (a literal listener), and the baselines with fixed, well-formed replies. Its
results say nothing about any language model.
"""
from __future__ import annotations

import json

from msa_core.llm import CachedBackend, Request

from . import stimuli


def _program(s: stimuli.Scenario) -> str:
    """A literal listener: the feeling is one the word is true of; goals are left at their prior."""
    if s.experiment == "state":
        return f"""var model = function() {{
  var hearts = uniformDraw([1, 2, 3, 4, 5])
  condition(flip(literal_meaning({{word: '{s.word}', hearts: hearts}})))
  return {{query1: hearts}}
}}"""
    return """var model = function() {
  var weight = mem(function(goal) { return uniformDraw([0.1, 0.3, 0.5, 0.7, 0.9]) })
  return {query1: weight('honest'), query2: weight('nice'), query3: weight('mean')}
}"""


class OfflineBackend(CachedBackend):
    name = fingerprint = "offline"
    cache = None

    def _answer(self, r: Request) -> str:
        u = r.user
        if u.startswith("You are given a scenario"):
            return "Rating: 8/10"
        if "You are labelling" in u:
            return json.dumps(dict(irony=False, linked_goals=False, separate_meanness=False, other=""))
        if "<START_SCENARIO>" in u:
            s = stimuli.parse(u[u.rindex("<START_SCENARIO>"):u.rindex("<END_SCENARIO>")])
            if "Write a world model in WebPPL" in u:
                return f"<START_WEBPPL_MODEL>\n{_program(s)}\n<END_WEBPPL_MODEL>"
            if "Write a natural language description" in u:
                return "<START_SCRATCHPAD>\nThe word is true of the feeling.\n<END_SCRATCHPAD>"
            return "<START_LANGUAGE_TO_WEBPPL_CODE>\n" + s.text() + "\n<END_LANGUAGE_TO_WEBPPL_CODE>"
        goal = "wanted to be" not in u
        if '"rationality"' in u:
            weights = {} if goal else dict(honest=0.5, nice=0.5, mean=0.5)
            return "Because. " + json.dumps(dict(rationality=2, heart_value=1.5, **weights))
        return json.dumps({f"query{i}": 0.5 if goal else 3 for i in range(1, 4 if goal else 2)})

    def _generate(self, requests):
        return [self._answer(r) for r in requests]
