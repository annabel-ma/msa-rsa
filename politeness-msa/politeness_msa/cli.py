"""Command-line entry point: `uv run polite <command> ...`. See the README for a full run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from msa_core import llm

from . import analysis, baselines, data, examples, paths, stimuli


def _cells(args) -> list[dict]:
    cells = [c for e in args.experiment for c in data.cells(e)]
    if args.match:
        cells = [c for c in cells if any(m in stimuli.make(c, 0).name for m in args.match)]
    if not cells:
        raise SystemExit("No condition matches")
    return cells[: args.limit] if args.limit else cells


def _backend(args) -> llm.CachedBackend:
    if args.backend == "offline":
        from .offline import OfflineBackend
        return OfflineBackend()
    return llm.make_backend(args, paths.OUTPUTS / "llm-cache.jsonl")


def _slug(args) -> str:
    if args.backend == "offline":
        return "offline"
    return llm.resolve_model(args.model).hf_id.replace("/", "__") + ("-thinking" if args.thinking else "")


def _suffix(args) -> str:
    """Output folder suffix for the explicit description level."""
    return "-explicit" if getattr(args, "description", "story") == "explicit" else ""


def _out(args, *parts: str) -> Path:
    out = Path(args.out) if args.out else paths.OUTPUTS.joinpath(*parts)
    out.mkdir(parents=True, exist_ok=True)
    return out


def cmd_stimuli(args):
    for c in _cells(args):
        s = stimuli.make(c, args.participant, args.description == "explicit")
        print(f"### {s.name}\n{s.text()}\n")


def cmd_prompts(args):
    """Print everything the language model is shown for one condition."""
    from msa_core import prompts

    from .application import Politeness

    c, app = _cells(args)[0], Politeness(args.examples, args.description)
    s = stimuli.make(c, 0, app.explicit)
    ex = app.examples(c, 0)
    for title, text in {
        "SYSTEM": app.system_prompt(), "MSA, PARSE STAGE": prompts.parse_prompt(ex, s.block()),
        "LM-DIRECT": baselines.judgment_prompt(s, False), "LM-COT": baselines.judgment_prompt(s, True), "LM-RSA": baselines.rsa_prompt(s),
    }.items():
        print(f"\n{'=' * 20} {title} {'=' * 20}\n{text}")


def cmd_rsa(args):
    """Fit Yoon et al.'s model to people with the authors' data-analysis code (no LM needed)."""
    from . import yoon

    out = _out(args, "rsa")
    samples, params = [], []
    for e in args.experiment:
        post = yoon.fit(e, chains=args.chains, samples=args.samples, burn=args.burn, seed=args.seed)
        post.to_csv(out / f"posterior_{e}.csv.gz", index=False)
        params.append(s := yoon.summary(e, post))
        print(s.round(3).to_string(index=False), flush=True)
        samples.append(yoon.posterior_predictive(e, post, draws=args.draws, seed=args.seed))
    pd.concat(samples).to_csv(out / "samples.csv", index=False)
    pd.concat(params).to_csv(out / "parameters.csv", index=False)
    print(f"wrote {out}")


def cmd_msa(args):
    from msa_core.pipeline import MSAConfig, run_msa

    from .application import Politeness

    cfg = MSAConfig(n_participants=args.participants, k_background=args.k_background, max_model_attempts=args.max_model_attempts,
                    repair=not args.no_repair, samples=args.particles, webppl_timeout=args.webppl_timeout, **({"webppl_workers": args.workers} if args.workers else {}))
    app = Politeness(args.examples, args.description)
    run_msa(app, _cells(args), _backend(args), cfg, _out(args, f"msa-{args.examples}{_suffix(args)}", _slug(args)))


def cmd_lm(args):
    baselines.run(args.kind, _cells(args), _backend(args), _out(args, f"lm-{args.kind}{_suffix(args)}", _slug(args)),
                  participants=args.participants, explicit=args.description == "explicit")


def cmd_label(args):
    from . import label

    for d in map(Path, args.run_dirs):
        df = label.label(d, _backend(args))
        print(df[list(label.LABELS)].mean().round(3).to_string())


def cmd_hand_label(args):
    from . import label

    d = Path(args.run_dir)
    if args.compare:
        print(label.agreement(d).round(3).to_string(index=False))
    else:
        print(f"Label the programs in {label.sheet(d, args.n)}, then run this again with --compare")


def cmd_analyze(args):
    df = data.read_samples(args.samples)
    out = _out(args, "analysis")
    comp = analysis.compare(df, n_boot=args.n_boot, reference=args.reference)
    tgt = analysis.targets(df, n_boot=args.n_boot)
    comp.to_csv(out / "comparison.csv", index=False)
    tgt.to_csv(out / "targets.csv", index=False)
    analysis.item_means(df).to_csv(out / "item_means.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 500, "display.max_columns", 30):
        for e in data.EXPERIMENTS:
            c = comp[(comp["experiment"] == e) & (comp["conditions"] == "all")]
            if len(c) > 1:
                print(f"\n== {e} inference, all conditions"), print(c.drop(columns=["experiment", "conditions"]).round(3).to_string(index=False))
        print("\n== Conditions where the original model fails (mean answers)")
        wide = tgt.pivot_table(index=["target", "word", "query"], columns="reasoner", values="mean", sort=False)
        people = tgt.groupby(["target", "word", "query"], sort=False)["human"].first()
        print(wide.assign(Human=people).round(2).to_string())
    print(f"\nwrote {out}")


def cmd_word_swap(args):
    from . import word_swap

    for d in map(Path, args.run_dirs):
        df = word_swap.test_run(d, workers=args.workers)
        word_swap.uses_word_samples(d).to_csv(d / "samples_uses_word.csv", index=False)
        print(f"\n{d}\n" + pd.crosstab(df["experiment"], df["result"], margins=True).to_string())


def cmd_discovery(args):
    """Whether MSA's programs add irony or linked goals, next to how those terms change Yoon et al.'s model."""
    from . import discovery

    out = _out(args, "analysis")
    tables = discovery.report([Path(d) for d in args.run_dirs], Path(args.rsa))
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        for name, df in tables.items():
            df.to_csv(out / f"discovery_{name}.csv", index=False)
            print(f"\n== {name.replace('_', ' ')}\n{df.round(3).to_string(index=False)}")
    ext = Path(args.rsa) / "extensions" / "samples.csv"
    if ext.exists():
        df = data.read_samples([ext])
        t = analysis.targets(df, n_boot=args.n_boot)
        t.to_csv(out / "discovery_extension_targets.csv", index=False)
        print("\n== extensions in the target conditions\n" +
              t.pivot_table(index=["target", "word", "query"], columns="reasoner", values="mean", sort=False)
              .assign(Human=t.groupby(["target", "word", "query"], sort=False)["human"].first()).round(2).to_string())
    print(f"\nwrote {out}")


def cmd_status(args):
    """How many synthesized programs worked, by condition."""
    for d in map(Path, args.run_dirs):
        jobs = pd.DataFrame(json.loads((d / "summary.json").read_text())["jobs"])
        t = jobs.groupby("scenario", sort=False).agg(ok=("ok", "sum"), of=("ok", "size"), failed_programs=("failed_attempts", "sum"))
        print(f"\n{d}: {jobs['ok'].sum()}/{len(jobs)} simulated participants answered, {jobs['failed_attempts'].sum()} programs failed")
        print(t.to_string())


def cmd_model_dir(args):
    print(_slug(args))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="polite")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, func, help, *, cells=False, model=False, out=False):
        p = sub.add_parser(name, help=help)
        p.set_defaults(func=func)
        if cells:
            p.add_argument("--experiment", "-e", nargs="+", choices=data.EXPERIMENTS, default=list(data.EXPERIMENTS))
            p.add_argument("--description", choices=stimuli.DESCRIPTIONS, default="story",
                           help="explicit adds a paragraph describing speakers' goals to every scenario")
            p.add_argument("--match", nargs="+", help="only conditions whose name contains one of these, e.g. state-mean-amazing")
            p.add_argument("--limit", type=int)
        if model:
            llm.add_llm_args(p)
            p.set_defaults(model="qwen3.8-27b")
        if out:
            p.add_argument("--out", help="output directory")
        return p

    p = add("stimuli", cmd_stimuli, "Print the scenarios", cells=True)
    p.add_argument("--participant", type=int, default=0)

    p = add("prompts", cmd_prompts, "Print what the language model is shown for one condition", cells=True)
    p.add_argument("--examples", choices=examples.SETS, default="held-out")

    p = add("rsa", cmd_rsa, "Fit Yoon et al.'s model to people with the authors' code (no LM needed)", out=True)
    p.add_argument("--experiment", "-e", nargs="+", choices=data.EXPERIMENTS, default=list(data.EXPERIMENTS))
    p.add_argument("--chains", type=int, default=2)
    p.add_argument("--samples", type=int, help="MCMC samples kept per chain (default: as in the paper)")
    p.add_argument("--burn", type=int, help="MCMC burn-in per chain (default: as in the paper)")
    p.add_argument("--draws", type=int, default=500, help="posterior samples averaged for the predictions")
    p.add_argument("--seed", type=int, default=0)

    p = add("msa", cmd_msa, "Run the Model Synthesis Architecture", cells=True, model=True, out=True)
    p.add_argument("--examples", choices=examples.SETS, default="held-out", help="worked examples to show the model")
    p.add_argument("--participants", "-n", type=int, default=10, help="synthesized programs per condition")
    p.add_argument("--k-background", type=int, default=8)
    p.add_argument("--max-model-attempts", type=int, default=10, help="attempts per program, counting repairs (paper: 5)")
    p.add_argument("--no-repair", action="store_true", help="resample failed programs without showing the LM the error, as in the paper")
    p.add_argument("--particles", type=int, help="SMC particles (default 2000)")
    p.add_argument("--webppl-timeout", type=float, default=300)
    p.add_argument("--workers", type=int, help="parallel WebPPL processes (default: CPUs - 1)")

    p = add("lm", cmd_lm, "Run a language-model baseline", cells=True, model=True, out=True)
    p.add_argument("kind", choices=list(baselines.KINDS))
    p.add_argument("--participants", "-n", type=int, help="default: as many as there were people (direct, cot) or 10 (rsa)")

    p = add("label", cmd_label, "Label what each synthesized program adds to the 2016 model", model=True)
    p.add_argument("run_dirs", nargs="+")

    p = add("hand-label", cmd_hand_label, "Make a blind labelling sheet, or --compare your labels with the LM's")
    p.add_argument("run_dir")
    p.add_argument("-n", type=int, default=40)
    p.add_argument("--compare", action="store_true")

    p = add("discovery", cmd_discovery, "Do MSA's programs add irony or linked goals, and do those terms improve Yoon's model?", out=True)
    p.add_argument("run_dirs", nargs="+", help="MSA run folders that have been labelled")
    p.add_argument("--rsa", default=str(paths.OUTPUTS / "rsa"), help="output folder of `polite rsa`")
    p.add_argument("--n-boot", type=int, default=2000)

    p = add("word-swap", cmd_word_swap, "Does each program's answer change when the speaker's word is swapped? "
            "Writes word_swap.csv and samples_uses_word.csv in each run folder")
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--workers", type=int, default=8)

    p = add("status", cmd_status, "How many programs worked in an MSA run")
    p.add_argument("run_dirs", nargs="+")

    add("model-dir", cmd_model_dir, "Print the output folder name for a --model (used by the cluster script)", model=True)

    p = add("analyze", cmd_analyze, "Compare reasoners with people", out=True)
    p.add_argument("samples", nargs="+", help="samples.csv files")
    p.add_argument("--reference", default="LM-RSA", help="reasoner the others' errors are compared with")
    p.add_argument("--n-boot", type=int, default=2000)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
