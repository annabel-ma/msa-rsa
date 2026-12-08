# MSA for polite speech

Applies the Model Synthesis Architecture (Wong et al., 2025) to the politeness experiments of
Yoon, Tessler, Goodman & Frank (2016), *Talking with tact*, and compares it with their model,
with that model's parameters chosen by a language model, and with the language model answering
directly or after chain-of-thought reasoning.

The MSA pipeline is in [`msa-core/`](../msa-core/README.md). This folder holds what is specific
to politeness.

## Setup

```bash
git submodule update --init           # the MSA authors' prompts and examples
(cd msa-core && npm install)          # WebPPL (needs Node.js)
cd politeness-msa && uv sync && uv run pytest
```

Human data are downloaded from [ejyoon/polgrice](https://github.com/ejyoon/polgrice) (pinned
commit) on first use.

## Running

The full experiment on a Slurm cluster with one H200 (Qwen4-35B-A3B, served with vLLM; set the
partition and account in the script):

```bash
cd politeness-msa && mkdir -p logs
sbatch scripts/cannon/run_all_qwen4.sbatch
```

[`scripts/cannon/steps.sh`](scripts/cannon/steps.sh) lists every step. Each can also be run alone:

| Command | |
|---|---|
| `uv run polite rsa` | Fit Yoon et al.'s model to people, with the authors' code |
| `uv run polite msa [--description explicit]` | MSA, at the story or explicit description level |
| `uv run polite lm rsa \| direct \| cot` | LM-RSA, LM-Direct, LM-CoT |
| `uv run polite word-swap <msa run>` | Rerun each program with the speaker's word swapped |
| `uv run polite analyze <samples.csv ...>` | Compare every reasoner with people |
| `uv run python scripts/make_figures.py <results>` | Draw the figures |

`--match state-mean-amazing -n 2` runs a small part; `--backend offline` runs without a model.

## Results

[`results/qwen4-final/`](results/README.md) has the final run: the analysis tables, every
synthesized program, and every reasoner's answers. [`figures/`](figures/) has the figures.

## Code

In `politeness_msa/`:

| | |
|---|---|
| `data.py` | The three experiments as one table |
| `stimuli.py` | The text of each trial |
| `application.py` | Politeness as an `msa-core` application |
| `examples/` | Worked examples: two RSA programs from *Probabilistic Language Understanding* (the MSA authors' diving example is in `msa-core`) |
| `programs.py` | Runs synthesized programs and checks their answers |
| `baselines.py` | LM-RSA, LM-Direct, LM-CoT |
| `yoon.py`, `yoon/` | Yoon et al.'s model and data analysis ([sources and changes](politeness_msa/yoon/README.md)) |
| `analysis.py` | R², RMSE, Wasserstein distance, bootstrap intervals |
| `word_swap.py` | Whether a program's answer depends on the speaker's word |

## Differences from the original methods

Yoon et al.:
- Word meanings are fixed at (yes + 1) / (n + 2) from the literal-meaning experiment, for every reasoner.
- Priors follow the authors' code: α ~ Uniform(0, 5) for state inference, Uniform(0, 10) for goal inference.
- One participant in the public goal-inference file has nice and mean swapped; we correct it
  (`data.human("goal", as_published=True)` gives the original).

Wong et al.:
- Evidence about what was said is scored with `observe`, and inference uses SMC (2,000 particles)
  instead of rejection sampling.
- Failed programs are repaired with the error shown, up to 10 attempts (`--no-repair` to resample instead).
- Mismatched argument names and `cache` count as errors, and answers must be on the question's scale.
- LM-Direct and LM-CoT give one answer per simulated participant, as each person did.
