"""What an application has to provide to run the MSA on its own task.

Subclass `Application`, implement the methods that raise NotImplementedError, and pass
an instance to `pipeline.run_msa`. An *item* is whatever the application calls one
question set (a vignette, a condition, ...); the pipeline only hands it back to these methods.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import prompts
from .examples import Example

if TYPE_CHECKING:
    from .pipeline import Job, MSAConfig


@dataclass
class Outcome:
    """The result of running one synthesized program.

    `answers` is in whatever form the application's `save` expects. A program that ran
    but did not answer every question properly should come back with an `error` instead,
    so that the pipeline resamples it.
    """
    answers: Any = None
    error: str | None = None
    program: str | None = None  # the exact program that was executed
    notes: dict = field(default_factory=dict)  # extra entries for summary.json

    @property
    def ok(self) -> bool:
        return self.error is None


class Application:
    # Whether the program-writing stage also gets the system prompt. The earlier stages always do.
    system_prompt_in_model_stage = True

    def system_prompt(self) -> str:
        """The authors' system prompt. Extend it to document extra helper functions."""
        return prompts.system_prompt()

    def tag(self, item) -> str:
        """Unique name of an item; seeds sampling and keys the LLM cache, so keep it stable."""
        raise NotImplementedError

    def dir_name(self, item) -> str:
        """Folder for an item's intermediate files."""
        raise NotImplementedError

    def scenario_block(self, item, participant: int) -> str:
        """`<START_SCENARIO> ... <END_SCENARIO>` with BACKGROUND, CONDITIONS and QUERIES."""
        raise NotImplementedError

    def examples(self, item, participant: int) -> list[Example]:
        """Worked examples to show, in order."""
        raise NotImplementedError

    def run_program(self, item, code: str, *, seed: int, cfg: "MSAConfig") -> Outcome:
        """Run a synthesized program and read its answers (see `webppl.run_model`)."""
        raise NotImplementedError

    def empty_notes(self) -> dict:
        """summary.json entries for a job with no working program."""
        return {}

    def save(self, jobs: "list[Job]", out_dir: Path) -> None:
        """Write the answers of the jobs that worked. Intermediates are saved by the pipeline."""
        raise NotImplementedError
