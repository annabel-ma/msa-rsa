"""Fill the authors' frame prompts (`msa-frame-prompts/`).

Each frame prompt has literal placeholder tokens such as
`<SCENARIO_INJECTED_HERE>`. We replace them verbatim and fail loudly if a
placeholder is missing, so a change to the release can't silently drop content.
"""
from __future__ import annotations

from functools import cache

from . import paths
from .examples import Example, render


@cache
def frame(name: str) -> str:
    return (paths.FRAME_PROMPTS / f"{name}.txt").read_text()


def _fill(template: str, **slots: str) -> str:
    for placeholder, value in slots.items():
        if placeholder not in template:
            raise KeyError(f"Placeholder {placeholder!r} not found in frame prompt")
        template = template.replace(placeholder, value)
    return template


def system_prompt() -> str:
    return frame("generate-system-prompt")


def parse_prompt(examples: list[Example], scenario_block: str) -> str:
    return _fill(
        frame("generate-parsing"),
        **{
            "<SHUFFLED EXAMPLES OF SCENARIOS AND START_LANGUAGE_TO_WEBPPL_CODE DELIMITED BLOCK INJECTED HERE>": render(examples, "parse"),
            "<SCENARIO_INJECTED_HERE>": scenario_block,
        },
    )


def score_parse_prompt(parse_block: str) -> str:
    return _fill(frame("score-parsing"), **{"<PARSE_INJECTED_HERE>": parse_block})


def background_prompt(examples: list[Example], scenario_block: str, parse_block: str) -> str:
    return _fill(
        frame("generate-informal-background-knowledge-and-dependency-graph"),
        **{
            "<SHUFFLED EXAMPLES UP TO DEPENDENCY GRAPH INJECTED HERE>": render(examples, "background"),
            "<SCENARIO_AND_PARSE_INJECTED_HERE>": f"{scenario_block}\n\n{parse_block}",
        },
    )


def score_background_prompt(scenario_block: str, scratchpad_block: str) -> str:
    return _fill(
        frame("score-informal-background-and-dependency-graph"),
        **{"<INJECTED_INFORMAL_BACKGROUND_AND_DEPENDENCY_GRAPH_HERE>": f"{scenario_block}\n\n{scratchpad_block}"},
    )


def model_prompt(examples: list[Example], scenario_block: str, parse_block: str, scratchpad_block: str) -> str:
    return _fill(
        frame("generate-model"),
        **{
            "<SHUFFLED EXAMPLES INCLUDING ALL SCENARIOS, PARSES, INFORMAL KNOWLEDGE, AND DEPENDENCY GRAPH, AND PROBABILISTIC PROGRAMS INJECTED HERE>": render(examples, "model"),
            "<SCENARIO, PARSE, INFORMAL KNOWLEDGE, AND DEPENDENCY GRAPH INJECTED HERE>": f"{scenario_block}\n\n{parse_block}\n\n{scratchpad_block}",
        },
    )


def repair_prompt(original: str, code: str, error: str) -> str:
    """The program-writing prompt again, with the last attempt and why it failed."""
    return (
        f"{original}\n\nYou already tried to write this model, but your program did not work. This was your program:\n\n{code}\n\n"
        f"This was the problem:\n{error}\n\n"
        "Write the whole model again with this problem fixed. Check the rest of the program for the same kind of mistake. Keep what "
        "the model says about the situation the same. As before, enclose it in <START_WEBPPL_MODEL> and <END_WEBPPL_MODEL>."
    )
