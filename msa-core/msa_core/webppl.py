"""Run synthesized WebPPL programs.

Generated programs follow the few-shot examples: a `var model = function() {...}`
whose return value is `{query1: ..., query2: ...}`, then
`var posterior = Infer({model: model, ...})` and `viz(posterior)`.

Before running a program we:
  1. prepend the helper functions that the system prompt tells the LM exist
     (`mean`, `argMax`, `any_previous_time_inclusive`, ...), plus any the application adds;
  2. drop the program's own final `Infer(...)` statement and `viz(...)` calls. `Infer`
     calls with an inline model, such as a listener inside a speaker, are left alone;
  3. append our own `Infer` with the application's settings and print the empirical
     posterior as JSON.

Install WebPPL with `npm install` in msa-core/ (needs Node.js), or globally with
`npm install -g webppl`.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from . import paths, prompts

MARKER = "__MSA_POSTERIOR_JSON__"


def webppl_command() -> list[str]:
    """`node <webppl>`, preferring a project-local Node in .tools/node (see README)."""
    nodes = [r / ".tools" / "node" / "bin" / "node" for r in paths.WEBPPL_ROOTS]
    node = next((str(n) for n in nodes if n.exists()), None) or shutil.which("node")
    scripts = [r / "node_modules" / "webppl" / "webppl" for r in paths.WEBPPL_ROOTS]
    script = next((s for s in scripts if s.exists()), None)
    if node and script:
        return [node, str(script)]
    found = shutil.which("webppl")
    if found:
        return [found]
    raise SystemExit("WebPPL not found. Run `npm install` in msa-core/ (needs Node.js).")


def helper_definitions() -> str:
    """The helper block quoted in the authors' system prompt."""
    sp = prompts.system_prompt()
    start = sp.index("The following helper functions are provided and can be used:")
    end = sp.index("Write models in a general way")
    body = sp[start:end].split("\n", 1)[1]
    return body.strip()


def _matching_paren(code: str, open_idx: int) -> int:
    depth, i, in_str = 0, open_idx, None
    while i < len(code):
        c = code[i]
        if in_str:
            if c == "\\":
                i += 1
            elif c == in_str:
                in_str = None
        elif code.startswith("//", i):  # an apostrophe in a comment does not open a string
            i = code.find("\n", i)
            if i < 0:
                break
        elif c in "'\"`":
            in_str = c
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError("Unbalanced parentheses in Infer(...) call")


def prepare_program(code: str, *, samples: int, method: str = "rejection", helpers: str = "") -> str:
    """`samples` is the number of samples, or of particles for SMC. `helpers` is extra code to prepend."""
    # The block tags, including XML-style variants such as </START_WEBPPL_MODEL> (Qwen4 writes these).
    code = re.sub(r"</?\s*(?:START|END)_WEBPPL_MODEL\s*/?>", "", code)
    code = re.sub(r"^\s*viz(?:\.\w+)?\(.*\);?\s*$", "", code, flags=re.M)

    model_fn = "model"
    m, args = None, ""
    for m in re.finditer(r"\bInfer\s*\(", code):
        pass
    if m is not None:
        open_idx = m.end() - 1
        close_idx = _matching_paren(code, open_idx)
        args = code[open_idx : close_idx + 1]
    if m is not None and not re.search(r"model\s*:\s*function\b", args):
        fm = re.search(r"model\s*:\s*([A-Za-z_]\w*)", args)
        if fm:
            model_fn = fm.group(1)
        # Remove the whole top-level statement containing this Infer call.
        line_start = code.rfind("\n", 0, m.start()) + 1
        stmt_end = close_idx + 1
        if stmt_end < len(code) and code[stmt_end] == ";":
            stmt_end += 1
        code = code[:line_start] + code[stmt_end:]

    size = "particles" if method == "SMC" else "samples"
    infer_opts = f"{{model: {model_fn}, method: '{method}', {size}: {samples}}}"
    footer = f"""
var __msa_posterior = Infer({infer_opts});
var __msa_support = __msa_posterior.support();
console.log('{MARKER}' + JSON.stringify({{
  support: __msa_support,
  probs: map(function(x) {{ return Math.exp(__msa_posterior.score(x)); }}, __msa_support)
}}));
"""
    provided = helper_definitions() + (f"\n\n{helpers.strip()}" if helpers else "")
    return f"// Helpers provided by the system prompt\n{provided}\n\n{code.strip()}\n{footer}"


@dataclass
class RunResult:
    ok: bool
    support: list | None = None
    probs: list[float] | None = None
    error: str | None = None
    program: str | None = None


def error_summary(error: str, program: str | None = None) -> str:
    """The message of a WebPPL error without its stack trace, and the line it points to."""
    lines = [ln.strip() for ln in error.splitlines()]
    msg = next((ln for ln in lines if re.match(r"(\w*Error|Uncaught)\b.*:", ln)), next((ln for ln in lines if ln), "unknown error"))
    at = re.search(r"\bLine (\d+)", msg) or re.search(r"\.wppl:(\d+)", error)
    source = (program or "").splitlines()
    if at and 0 < int(at.group(1)) <= len(source):
        # Line numbers count the helpers we prepend, so quote the line instead of numbering it.
        msg = re.sub(r"Line \d+: ", "", msg) + f"\nThe problem is at this line:\n{source[int(at.group(1)) - 1].strip()}"
    return msg


def run_program(program: str, *, timeout: float = 600, random_seed: int | None = None) -> RunResult:
    with tempfile.NamedTemporaryFile("w", suffix=".wppl", delete=False) as f:
        f.write(program)
        path = f.name
    cmd = [*webppl_command(), path]
    if random_seed is not None:
        cmd += ["--random-seed", str(random_seed)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return RunResult(False, error=f"timeout after {timeout}s", program=program)
    finally:
        Path(path).unlink(missing_ok=True)
    for line in proc.stdout.splitlines():
        if line.startswith(MARKER):
            data = json.loads(line[len(MARKER):])
            return RunResult(True, data["support"], data["probs"], program=program)
    err = (proc.stderr or proc.stdout).strip()
    return RunResult(False, error=err[-3000:] or f"exit code {proc.returncode}", program=program)


def run_model(code: str, *, samples: int, method: str = "rejection", helpers: str = "", timeout: float = 600,
              random_seed: int | None = None) -> RunResult:
    try:
        program = prepare_program(code, samples=samples, method=method, helpers=helpers)
    except ValueError as e:
        return RunResult(False, error=str(e), program=code)
    return run_program(program, timeout=timeout, random_seed=random_seed)
