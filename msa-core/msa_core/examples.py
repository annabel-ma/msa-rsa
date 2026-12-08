"""Worked examples, the few-shot material of every MSA prompt.

An example is one file with a block per stage:

    <START_SCENARIO> ... <END_SCENARIO>
    <START_LANGUAGE_TO_WEBPPL_CODE> ... <END_LANGUAGE_TO_WEBPPL_CODE>   (parse)
    <START_SCRATCHPAD> ... <START_CONCEPT_TRACE> ... <END_SCRATCHPAD>   (background + graph)
    <START_WEBPPL_MODEL> ... <END_WEBPPL_MODEL>                         (program)

Each stage's prompt shows the examples cut after the block that stage produces.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import paths

STAGE_END_TAG = {
    "parse": "<END_LANGUAGE_TO_WEBPPL_CODE>",
    "background": "<END_SCRATCHPAD>",
    "model": "<END_WEBPPL_MODEL>",
}


@dataclass
class Example:
    name: str
    text: str

    def upto(self, stage: str) -> str:
        tag = STAGE_END_TAG[stage]
        i = self.text.find(tag)
        if i < 0:
            raise ValueError(f"Example {self.name} has no {tag}")
        return self.text[: i + len(tag)].strip()

    def block(self, start: str, end: str) -> str:
        i, j = self.text.find(start), self.text.find(end)
        return self.text[i : j + len(end)]


def load_example(example_set: str, name: str) -> Example:
    """One of the MSA authors' worked examples, e.g. load_example("e1-e2", "diving")."""
    return Example(name, (paths.EXAMPLE_SCENARIOS / example_set / f"{name}.txt").read_text())


def render(examples: list[Example], stage: str) -> str:
    return "\n\n".join(e.upto(stage) for e in examples)
