# Yoon et al.'s model and data analysis

Code by Erica Yoon and Michael Henry Tessler, from https://github.com/ejyoon/polgrice
(commit 91c7d26, the latest). Model: Yoon, Tessler, Goodman & Frank (2016), *Talking with
tact: Polite language as a balance between kindness and informativity*, CogSci.
`yoon.py` passes data in (as `dataFromR`, the way rwebppl does) and reads results back. It
does not compute anything about the model itself.

| File | Source | Changes |
|---|---|---|
| `pRSA.wppl` | `pRSA` string in `model/bda_politeRSA-rwebppl.Rmd` (M. H. Tessler, Nov 2016), the latest version of the 2016 model | One line, marked `CHANGED`: listener1 returns the speaker's goal weights when the true state is given (goal inference). The notebook returned only the state. The authors' Jan 2017 version of the same listener (`model/bda_politeRSA-L2G-wNeg-rwebppl.Rmd`) returns the goal weights. |
| `bda_state.wppl` | `dataAnalysisModel` string in the same notebook (state inference, Experiment 2) | lodash 4 API updates for WebPPL 0.9.15, listed at the top of the file. |
| `bda_goal.wppl` | `model/BDA_politeRSA.wppl` (goal inference, Experiment 3), the latest goal analysis for this data (copied unchanged to `original/`) | Ported to `pRSA.wppl` and current WebPPL, as listed at the top of the file. Its likelihood, priors (λ 0–20, α 0–10, drift kernels) and use of ratings rounded to the five weight bins are unchanged. |

The authors' latest goal-inference notebook (`bda_politeRSA-L2G-wNeg-rwebppl.Rmd`, Jan 2017)
is for a later model (negated utterances, no meanness) and never conditions on data, so it is
not used.

What we chose, because the authors' code leaves it open:

- **Literal semantics.** The notebook passes one number per word and state, estimated from
  Experiment 1 with a Binomial likelihood and a uniform prior. We pass that posterior's mean,
  (yes + 1)/(n + 2). Its mode, yes/n, is exactly 0 for three cells ("okay" at 1 heart,
  "amazing" at 2, "terrible" at 4), which would make words people actually said impossible.
  The authors' own runs never hit 0: the notebook estimated the mode from samples, and
  `BDA_politeRSA.wppl` sampled the semantics.
- **Iterations.** The paper: 2 chains of 100,000 iterations, the first 50,000 discarded (state);
  2 chains of 40,000, the first 20,000 discarded (goals). The files in the repo have smaller
  test values, so we use the paper's (`yoon.PAPER_MCMC`).
- **Data.** Participants' answers from the public `state_sites.csv` and `goal_sites.csv` (US),
  with the correction to participant 22-2 described in `data.py`. Goal ratings are rounded to
  the nearest weight bin (0.1, 0.3, 0.5, 0.7, 0.9), as in the authors' `goal_unknown_rounded.csv`.
- **Predictions.** The authors' analysis records each condition's expected answer. For the
  comparison with people, we need the full distribution, so `yoon.posterior_predictive` runs
  `pRSA.wppl`'s listener1 for 500 posterior samples and averages them.

Checked: with the same parameters and semantics, `pRSA.wppl` agrees with our earlier NumPy
implementation of the model to within 1e-14, for both experiments.
