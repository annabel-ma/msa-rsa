# Replicating the original MSA paper

Code to replicate Wong, Collins et al. (CogSci 2025), *Modeling Open-World
Cognition as On-Demand Synthesis of Probabilistic Models*
([arXiv:2507.12547](https://arxiv.org/abs/2507.12547)).

The authors released stimuli and prompts
([lio-wong/msa-cogsci-2025-data](https://github.com/lio-wong/msa-cogsci-2025-data),
included here as the `msa-cogsci-2025-data/` submodule). They did not release
code, human responses, the hand-crafted models or the Exp. 3 vignettes. This
folder and [`msa-core/`](../msa-core/README.md), which holds the parts that other projects reuse,
fill in the code.

## Setup

```bash
git submodule update --init          # fetch the authors' data release
(cd msa-core && npm install)         # WebPPL 0.9.15 into msa-core/node_modules (needs Node.js)
cd original-msa-replication
uv sync                              # Python deps
```

A WebPPL or Node.js install already in this folder still works.

No system Node (e.g. on a cluster without root)? From `msa-core/`, unpack an official build into
`.tools/node`, which the runner uses automatically:

```bash
V=v26.13.1; P=linux-x64                     # or darwin-arm64
mkdir -p .tools && curl -fsSL https://nodejs.org/dist/$V/node-$V-$P.tar.xz | tar -xJ -C .tools
mv .tools/node-$V-$P .tools/node && PATH="$PWD/.tools/node/bin:$PATH" npm install
```

### Local GPU inference

No external API is used. Models run on your own GPU through vLLM (Linux + CUDA):

```bash
uv sync --extra gpu
```

| `--model` | Hugging Face id | GPU memory |
|---|---|---|
| `llama-3.1-70b` (default, the paper's model) | `meta-llama/Llama-3.1-70B-Instruct` | ~140 GB bf16 (`--tp 2` on 2x80 GB) |
| `llama-3.1-8b` | `meta-llama/Llama-3.1-8B-Instruct` | ~16 GB, for smoke tests |
| `qwen3.8-27b` | `Qwen/Qwen3.8-27B` | ~54 GB bf16 (one 80 GB GPU) |
| `qwen3.8-27b-fp8` | `Qwen/Qwen3.8-27B-FP8` | ~27 GB (one 40-48 GB GPU) |

Any other Hugging Face id also works. Qwen3.8 runs with thinking **off** by
default, since the paper's model was a non-reasoning LM; pass `--thinking`
(and optionally `--reasoning-effort low|medium|xhigh`) to turn it on. For
Qwen we load text-only (`language_model_only`) and use the model card's
recommended `top_p`/`top_k`/`presence_penalty`; temperatures always follow the
paper's per-stage values.

To serve the model separately instead (e.g. a shared GPU box), start
`vllm serve Qwen/Qwen3.8-27B --reasoning-parser qwen3 --language-model-only`
and pass `--backend server --base-url http://<host>:8000/v1 --model qwen3.8-27b`.

`--backend replay:e1-e2/canoe-racing` answers every stage with the authors'
own worked example, so the plumbing can be tested on a laptop.

### Harvard Cannon (FASRC)

Scripts in `scripts/cannon/` keep model weights and caches on netscratch
(`MSA_SCRATCH`, default `/n/netscratch/mweber_lab/Everyone/$USER/msa-rsa`)
rather than the 95 GB home quota. Don't run them on a login node. Jobs default
to the lab partition `mweber_gpu` (4x H200 per node, 14-day limit).

```bash
# once, inside an interactive GPU session (salloc -p gpu --gres=gpu:nvidia_a100-sxm4-80gb:1 ...)
bash scripts/cannon/setup.sh       # uv sync --extra gpu, local Node + WebPPL, replay check

# full runs as batch jobs, from original-msa-replication/
mkdir -p logs
sbatch -A mweber_lab scripts/cannon/run.sbatch msa -e e1 --model qwen3.8-27b
sbatch -A mweber_lab --gres=gpu:nvidia_h200:2 scripts/cannon/run.sbatch msa -e e1 --model llama-3.1-70b --tp 2
```

Tested on one A100-80GB (vLLM 0.34.0, torch 2.14): Qwen3.8-27B in bf16
ran 2 Exp. 1 vignettes x 2 participants with all 4 programs running on
the first attempt. Llama-3.1 is gated on Hugging Face, so accept its licence
and `hf auth login` before using it.

## Commands

```bash
uv run msa-rep stimuli -e e1         # list the Exp. 1 vignettes that were run, and flag malformed questions
uv run msa-rep prompts -e e2 --limit 1   # print an assembled prompt for checking

# Offline plumbing check (no GPU): replays the authors' worked canoe example through every stage
uv run msa-rep msa --example-scenario e1-e2/canoe-racing --backend replay:e1-e2/canoe-racing -n 1 --samples 200

# The MSA (paper settings: 10 participants, 8 background candidates, rejection sampling)
uv run msa-rep msa -e e1 --model llama-3.1-70b --tp 2
uv run msa-rep msa -e e2 --model qwen3.8-27b
uv run msa-rep msa -e e1 --sport canoe-racing --limit 2 -n 2 --model llama-3.1-8b   # quick trial

# Hand-crafted symbolic models (Exp. 1-2), no LM needed
uv run msa-rep gold -e e1
uv run msa-rep gold -e e1 --limit 1 --print    # show the generated program

# LM-only baselines (10 simulated participants per vignette, T=1.0)
uv run msa-rep baseline -e e1 --model qwen3.8-27b            # LM-Direct
uv run msa-rep baseline -e e1 --model qwen3.8-27b --cot      # LM-CoT

# Compare everything to people (needs a samples CSV of human data, see below)
uv run msa-rep analyze outputs/*/e1/*/samples.csv data/human-e1.csv
```

### What `msa` writes

`outputs/msa/<exp>/<model>/<vignette>/p<k>/` holds every intermediate for
simulated participant k: `parse.txt`, `background_<i>.txt` (with its LM score),
`background_best.txt`, any `failed_model_<i>.wppl` (with the error), the
accepted `model.wppl` and the exact `program_run.wppl`. `summary.json` lists
per-participant success, retries and which queries were rescaled from [0, 1]
to 0-100. `samples.csv` holds the posteriors.

Every LM reply is cached under `outputs/llm-cache.d/`, one file per process,
so a rerun replays finished generations and many Slurm jobs can share the
cache safely over NFS. (An older single-file `outputs/llm-cache.jsonl` is still
read.)

### Data format

Every reasoner writes `samples.csv` with one row per sample:

`reasoner, experiment, scenario, sport, query, qtype, participant, value, weight`

`value` is on the 0-100 scale and `weight` sums to 1 within each
(reasoner, scenario, query, participant). Put human data in the same format with
`reasoner = Human`, one row per slider click, weight 0.2 for each of a person's
5 clicks.

### Analysis

`analyze` writes `human_model_comparison.csv` (R^2, Wasserstein distance and
TVD per experiment x sport x query type, with bootstrap CIs and the human
split-half ceiling), `cross_reasoner_r2.csv` (the Fig. 7A-C heatmaps) and
`item_means.csv` (the Fig. 6 scatterplots). WD is measured in units of bins
(10 bins over 0-100); the paper doesn't state its units.

`resources/paper-fig7-r2.csv` holds the R^2 values printed in the paper's
Fig. 7A-B heatmaps (Exp. 1-2, every pair of reasoners including humans),
transcribed by hand from arXiv v1, page 12. `paper-check` compares a run with
it, with no human data needed:

```bash
uv run msa-rep paper-check outputs/{msa,lm-direct,lm-cot}/e[12]/meta-llama__Llama-3.1-70B-Instruct/samples.csv \
    outputs/hand-crafted/e[12]/samples.csv
```

For every Fig. 7 cell it prints the paper's R^2, ours, and a 95% interval from
resampling our participants; a cell "agrees" if the paper's value is inside
that interval or within `--tol` (0.05) of ours. The interval covers only our
sampling noise, not the paper's, so the test is strict. Check one LM at a time
(the samples files don't record the model). A cell that differs is not proof of
a bug: R^2 over 14-21 items is noisy, and pairs with the hand-crafted models or
the LM baselines also test our reconstructions of those. Matching R^2 also
doesn't check the response scale; only the human comparison (WD) does.

## Layout

The LLM backends, prompts, pipeline and WebPPL runner are in [`msa-core/`](../msa-core/README.md).
This folder has what is specific to the paper's experiments:

| Module | What it does |
|---|---|
| `msa_replication/olympics.py` | The Model Olympics as an application of `msa-core` |
| `msa_replication/stimuli.py` | Loads vignettes, classifies the 8 questions (constant / temporal / prediction), parses match sentences |
| `msa_replication/examples.py` | Which worked examples each vignette is shown (held out by sport) |
| `msa_replication/programs.py` | Reads program outputs on the 0-100 response scale |
| `msa_replication/gold.py` | Hand-crafted models per sport, built from the authors' example programs |
| `msa_replication/baselines.py` | LM-Direct / LM-CoT from the authors' template, plus our reconstructed instructions and scales in `resources/lm-baseline/` |
| `msa_replication/analysis.py` | R^2, binned Wasserstein / TVD, bootstrap CIs, split-half ceiling, cross-reasoner R^2 |
| `msa_replication/results.py` | Long-format samples CSV shared by every reasoner |

## Choices the paper leaves open

- **Inference settings.** The example programs end with MCMC; we always swap in
  rejection sampling with the paper's sample counts.
- **Output scale.** The examples return P(team 2 wins) in [0, 1] for prediction
  queries. Any query whose samples all fall in [0, 1] is multiplied by 100.
- **Retries.** "Return the first synthesized model that compiles" is done by
  resampling the model stage (new seed) up to `--max-model-attempts` (default 5).
- **Reading LM-baseline answers.** The template asks for
  `{"query1": [...], ...}`, but Llama-3.1-70B's chain-of-thought replies
  mostly write `"Query 1"`, drop the braces, or answer each question in its own
  object. We accept any of these (a complete JSON object first, otherwise the
  last `query N: [...]` list for each N). Replies still unreadable are
  resampled, up to 5 attempts per participant.
- **Scoring.** The score prompts don't ask for a format, so we take the first
  "x/10" or "rating: x" in the reply. Ties go to the earliest candidate.
- **Hand-crafted models.** The authors' are unreleased. Ours (`gold.py`) reuse
  the background code of the authors' worked example program for each sport and
  add the vignette's conditions and queries. Their mean answers are within about
  1-2 points (of 100) of the gold-model values plotted in the paper's Fig. 12.
  We run the example code as written, including a call,
  `intrinsic_strength(athlete)`, that was meant to tie effort and shooting
  accuracy to strength but in practice returns an unrelated random draw. The
  paper's values match this version and not a repaired one. See the docstring
  in `gold.py`.

## Notes on the release

- `cogsci-batch` lists 7 vignettes per sport (21 in total). The paper reports
  6 per sport (18), after dropping one "which contained an error in the
  questions that asked about an athlete who was actually not part of a
  particular match". `msa-rep stimuli --all` finds that error only in
  `confounded-opponent-11`, which is not in the batch, so the vignette that
  was dropped can't be identified from the release.
- The release has 15 evidence motifs per sport. The paper says 16.
