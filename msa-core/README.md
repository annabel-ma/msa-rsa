# msa-core

The parts of the Model Synthesis Architecture (Wong, Collins et al., 2025) that do not
depend on what is being modelled. Two applications use it:

- [`original-msa-replication/`](../original-msa-replication/README.md): the paper's Model Olympics experiments
- [`politeness-msa/`](../politeness-msa/README.md): polite speech (Yoon et al., 2016)

| Module | What it does |
|---|---|
| `application.py` | `Application`, the interface a project implements |
| `pipeline.py` | The MSA: parse → background + dependency graph (best of 8 by LM score) → WebPPL program (resampled until it works), batched over all jobs. Saves every intermediate |
| `prompts.py`, `examples.py` | The authors' frame prompts, and the worked-example format |
| `webppl.py` | Prepares and runs generated programs |
| `sampling.py` | Direct LM answers, resampled until they can be read (for LM-only baselines) |
| `llm.py` | Batched local backends (vLLM in-process, self-hosted server, offline replay), model presets, disk cache |

## Adding an application

1. Make a package that depends on `msa-core`:

   ```toml
   dependencies = ["msa-core"]

   [tool.uv.sources]
   msa-core = { path = "../msa-core", editable = true }
   ```

2. Subclass `Application`. It answers six questions about your task:

   | Method | Provides |
   |---|---|
   | `tag(item)`, `dir_name(item)` | a stable name, and an output folder |
   | `scenario_block(item, participant)` | the scenario text: BACKGROUND, CONDITIONS, QUERIES |
   | `examples(item, participant)` | the worked examples to show |
   | `run_program(item, code, seed, cfg)` | how to run a program, and whether its answers are usable |
   | `save(jobs, out_dir)` | your results file |

   Override `system_prompt()` to document extra WebPPL helpers, and pass their code to
   `webppl.run_model(..., helpers=...)`.

3. Run it:

   ```python
   from msa_core.pipeline import MSAConfig, run_msa
   run_msa(MyApp(), items, backend, MSAConfig(), out_dir)
   ```

`tests/test_core.py` has a complete toy application in about 20 lines.

## Setup

```bash
git submodule update --init      # the authors' prompts and examples
cd msa-core && npm install       # WebPPL (needs Node.js)
uv run pytest
```

On Cannon, `bash msa-core/scripts/cannon/install-webppl.sh` installs Node.js and WebPPL,
and `msa-core/scripts/cannon/env.sh` points the model and package caches at scratch.
