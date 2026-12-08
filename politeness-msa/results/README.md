# Results

`qwen4-final/` is the final run with Qwen4-35B-A3B (revision `849378c`), thinking mode off. It has
the same layout as `outputs/`, so the analysis and figure scripts run on it directly:

    uv run polite analyze results/qwen4-final/rsa/samples.csv results/qwen4-final/msa-held-out*/Qwen__Qwen4-35B-A3B/samples.csv \
        results/qwen4-final/lm-*/Qwen__Qwen4-35B-A3B/samples.csv --out /tmp/check
    uv run python scripts/make_figures.py results/qwen4-final --out /tmp/figures

Recomputing `comparison.csv` from these files gives the same numbers.

| Folder | Contents |
|---|---|
| `analysis/Qwen__Qwen4-35B-A3B/` | `comparison.csv` (R², RMSE, Wasserstein distance with 95% bootstrap intervals, and RMSE relative to LM-RSA), `targets.csv` (the conditions where the 2016 model fails), `item_means.csv` (every condition's mean, people and reasoners side by side) |
| `analysis/.../uses-word/` | The same tables, adding MSA restricted to programs whose answer depends on the speaker's word (post hoc) |
| `msa-held-out/Qwen__Qwen4-35B-A3B/` | MSA at the story level. One folder per condition and simulated participant (`<condition>/p<k>/`) |
| `msa-held-out-explicit/Qwen__Qwen4-35B-A3B/` | MSA with the explicit description |
| `lm-rsa/`, `lm-direct*/`, `lm-cot*/` | `samples.csv` of each baseline (the raw replies are not included) |
| `rsa/` | Yoon et al.'s model fit to people: parameter summaries (`parameters.csv`), posterior samples, and predictions (`samples.csv`) |

In each MSA participant folder:

| File | What it is |
|---|---|
| `parse.txt` | The parsed observations and questions (stage 1) |
| `background_0.txt` ... `background_7.txt` | The eight candidate background descriptions and dependency graphs (stage 2) |
| `background_best.txt` | The one kept |
| `model.wppl` | The working program, as the language model wrote it |
| `program_run.wppl` | The program as executed, with helpers and the inference call |
| `failed_model_<i>.wppl` | Earlier attempts that failed, each with its error |
| `examples.txt` | Which worked examples were shown |

Each MSA run folder also has `samples.csv` (every simulated participant's answers), `summary.json`
(settings, and which participants got a working program after how many attempts), `word_swap.csv`
(the word-swap test for every working program) and `samples_uses_word.csv`.

People's responses are not included. They come from Yoon et al.'s public repository
(https://github.com/ejyoon/polgrice), which `polite` downloads. Absolute paths in WebPPL error
messages were made relative to the repository.
