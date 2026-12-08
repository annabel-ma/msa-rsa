# Figures (Qwen4-35B-A3B)

Drawn by `scripts/make_figures.py` from the full Qwen4-35B-A3B run (revision `849378c`):

| File | Shows |
|---|---|
| `state_Qwen4-35B-A3B.png` | Inferred feeling by word and goal (Yoon et al.'s Fig. 3) |
| `scatter_Qwen4-35B-A3B.png` | People vs. each reasoner, one point per condition (Wong et al.'s Fig. 6) |
| `scatter_compact_Qwen4-35B-A3B.png` | The same, one column per reasoner and one row per experiment (fits one page width) |
| `r2_Qwen4-35B-A3B.png` | R² between every pair of reasoners (Wong et al.'s Fig. 7A-C) |
| `wd_Qwen4-35B-A3B.png` | Wasserstein distance to people, with 95% intervals (Wong et al.'s Fig. 7D-F) |

All figures use every working program (the main analysis), at the story level.

To redraw:

    uv run python scripts/make_figures.py results/qwen4-final --model Qwen__Qwen4-35B-A3B --out figures
