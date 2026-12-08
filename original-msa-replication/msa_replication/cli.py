"""Command-line entry point: `uv run msa-rep <command> ...`."""
from __future__ import annotations

import argparse
import random
from pathlib import Path

from msa_core import llm, prompts
from msa_core.examples import load_example

from . import examples, paths, stimuli


def _example_scenario(spec: str, experiment: str) -> stimuli.Scenario:
    set_name, _, name = spec.rpartition("/")
    ex = load_example(set_name or "e1-e2", name)
    body = ex.block("<START_SCENARIO>", "<END_SCENARIO>")
    body = body.replace("<START_SCENARIO>", "").replace("<END_SCENARIO>", "")
    return stimuli.parse_scenario_text(body, f"example-{name}", experiment)


def _scenarios(args) -> list[stimuli.Scenario]:
    if getattr(args, "example_scenario", None):
        return [_example_scenario(args.example_scenario, args.experiment)]
    d = Path(args.scenarios_dir) if args.scenarios_dir else None
    if args.all or (d and args.experiment == "e3"):
        items = stimuli.load_all(args.experiment, d)
    else:
        items = stimuli.load_batch(args.experiment, d)
    if args.sport:
        items = [s for s in items if s.sport == args.sport]
    if args.match:
        items = [s for s in items if args.match in s.name]
    if args.limit:
        items = items[: args.limit]
    return items


def cmd_stimuli(args):
    for s in _scenarios(args):
        problems = stimuli.check_scenario(s)
        flag = "  !! " + "; ".join(problems) if problems else ""
        print(f"{s.sport:13s} {s.motif:45s} {len(s.conditions)} cond, {len(s.queries)} q{flag}")


def cmd_prompts(args):
    """Print the stage-1 prompt for one vignette, to check prompt assembly."""
    s = _scenarios(args)[0]
    ex = examples.held_out_examples(s.sport, s.experiment, random.Random(args.seed))
    print("=== SYSTEM ===\n" + prompts.system_prompt())
    print("\n=== USER (parse stage) ===\n" + prompts.parse_prompt(ex, s.block()))
    print(f"\n[held-out examples: {[e.name for e in ex]}]")


def _model_slug(backend) -> str:
    return backend.name.replace("/", "__").replace(":", "_")


def cmd_msa(args):
    from msa_core.pipeline import MSAConfig, run_msa

    from .olympics import ModelOlympics

    scenarios = _scenarios(args)
    backend = llm.make_backend(args, paths.OUTPUTS / "llm-cache.jsonl")
    slug = _model_slug(backend) + ("-thinking" if getattr(args, "thinking", False) else "")
    out_dir = Path(args.out) if args.out else paths.OUTPUTS / "msa" / args.experiment / slug
    cfg = MSAConfig(
        n_participants=args.participants, k_background=args.k_background,
        max_model_attempts=args.max_model_attempts, samples=args.samples,
        webppl_timeout=args.webppl_timeout, **({"webppl_workers": args.workers} if args.workers else {}),
    )
    run_msa(ModelOlympics(), scenarios, backend, cfg, out_dir)


def cmd_baseline(args):
    from .baselines import run_baseline

    scenarios = _scenarios(args)
    backend = llm.make_backend(args, paths.OUTPUTS / "llm-cache.jsonl")
    kind = "lm-cot" if args.cot else "lm-direct"
    out_dir = Path(args.out) if args.out else paths.OUTPUTS / kind / args.experiment / _model_slug(backend)
    run_baseline(scenarios, backend, cot=args.cot, n_participants=args.participants,
                 temperature=args.temperature, out_dir=out_dir)


def cmd_gold(args):
    from .gold import gold_model, run_gold

    scenarios = _scenarios(args)
    if args.print:
        print(gold_model(scenarios[0]))
        return
    out_dir = Path(args.out) if args.out else paths.OUTPUTS / "hand-crafted" / args.experiment
    run_gold(scenarios, n_participants=args.participants, samples=args.samples,
             timeout=args.webppl_timeout, workers=args.workers, out_dir=out_dir)


def cmd_analyze(args):
    import pandas as pd

    from . import analysis

    df = analysis.load([Path(p) for p in args.samples])
    out = Path(args.out) if args.out else paths.OUTPUTS / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    comp = analysis.compare(df, n_boot=args.n_boot, seed=args.seed)
    comp.to_csv(out / "human_model_comparison.csv", index=False)
    analysis.cross_reasoner_r2(df).to_csv(out / "cross_reasoner_r2.csv", index=False)
    analysis.item_means(df).to_csv(out / "item_means.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 500, "display.precision", 3):
        for metric in ("r2", "wd"):
            print(f"\n== {metric} (rows: experiment/sport/reasoner, cols: query type)")
            print(comp.pivot_table(index=["experiment", "sport", "reasoner"], columns="qtype", values=metric))
    print(f"\nwrote {out}")


def cmd_paper_check(args):
    import pandas as pd

    from . import analysis

    files = [Path(p) for p in args.samples]
    seen: dict[tuple[str, str], Path] = {}
    for f in files:
        for r, e in pd.read_csv(f, usecols=["reasoner", "experiment"]).drop_duplicates().itertuples(index=False):
            if (r, e) in seen:
                raise SystemExit(f"{r} / {e} appears in both {seen[r, e]} and {f}; "
                                 "check one LM's results at a time (e.g. only the Qwen__... or meta-llama__... files).")
            seen[r, e] = f
    res = analysis.paper_check(analysis.load(files), n_boot=args.n_boot, seed=args.seed, tol=args.tol)
    if res.empty:
        raise SystemExit("No Fig. 7 cells match these files (need at least two reasoners for Exp. 1 or 2).")
    out = Path(args.out) if args.out else paths.OUTPUTS / "analysis" / "paper_check.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False)

    res["pair"] = res["a"] + " vs " + res["b"]
    tally = res.groupby(["pair", "qtype"])["verdict"].agg(lambda s: f"{(s == 'agrees').sum()}/{len(s)}")
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(f"Cells that agree with the paper's Fig. 7 (inside our 95% interval or within {args.tol}),"
              f" by pair and question type:\n")
        print(tally.unstack("qtype").reindex(columns=list(analysis.QTYPES)).fillna("-").to_string())
        bad = res[res["verdict"] == "differs"].assign(gap=lambda x: x["diff"].abs()).sort_values("gap", ascending=False)
        print(f"\n{len(res) - len(bad)}/{len(res)} cells agree. Cells that differ, largest gap first:\n")
        if bad.empty:
            print("  (none)")
        else:
            print(bad[["experiment", "sport", "qtype", "pair", "paper", "ours", "lo", "hi"]]
                  .round(2).to_string(index=False))
    print(f"\nwrote {out}")


def add_scenario_args(p):
    p.add_argument("--experiment", "-e", default="e1", choices=["e1", "e2", "e3"])
    p.add_argument("--scenarios-dir", help="Directory of vignette .txt files (needed for e3)")
    p.add_argument("--all", action="store_true", help="Use every vignette, not just cogsci-batch")
    p.add_argument("--sport", choices=stimuli.SPORTS)
    p.add_argument("--match", help="Only vignettes whose name contains this string")
    p.add_argument("--limit", type=int)
    p.add_argument("--example-scenario", metavar="SET/NAME",
                   help="run on a worked example's own scenario, e.g. e1-e2/canoe-racing (for replay tests)")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="msa-rep")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("stimuli", help="List vignettes and flag malformed questions")
    add_scenario_args(p)
    p.set_defaults(func=cmd_stimuli)

    p = sub.add_parser("prompts", help="Print the assembled parse-stage prompt for one vignette")
    add_scenario_args(p)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_prompts)
    p = sub.add_parser("msa", help="Run the Model Synthesis Architecture")
    add_scenario_args(p)
    llm.add_llm_args(p)
    p.add_argument("--participants", "-n", type=int, default=10, help="simulated participants per vignette")
    p.add_argument("--k-background", type=int, default=8)
    p.add_argument("--max-model-attempts", type=int, default=5)
    p.add_argument("--samples", type=int, help="rejection samples (default 1000 for e1/e2, 500 for e3)")
    p.add_argument("--webppl-timeout", type=float, default=900)
    p.add_argument("--workers", type=int, help="parallel WebPPL processes (default: CPUs - 1)")
    p.add_argument("--out", help="output directory (default outputs/msa/<exp>/<model>)")
    p.set_defaults(func=cmd_msa)

    p = sub.add_parser("baseline", help="Run the LM-Direct or LM-CoT baseline")
    add_scenario_args(p)
    llm.add_llm_args(p)
    p.add_argument("--cot", action="store_true", help="chain-of-thought variant")
    p.add_argument("--participants", "-n", type=int, default=10)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--out")
    p.set_defaults(func=cmd_baseline)

    p = sub.add_parser("gold", help="Run the hand-crafted symbolic models (Exp. 1-2 baseline)")
    add_scenario_args(p)
    p.add_argument("--participants", "-n", type=int, default=10)
    p.add_argument("--samples", type=int, default=1000)
    p.add_argument("--webppl-timeout", type=float, default=900)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--print", action="store_true", help="print the generated program for the first vignette")
    p.add_argument("--out")
    p.set_defaults(func=cmd_gold)

    p = sub.add_parser("analyze", help="Compare reasoners to human judgments (R^2, Wasserstein, TVD)")
    p.add_argument("samples", nargs="+", help="samples.csv files, including one with reasoner=Human")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out")
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("paper-check", help="Compare cross-reasoner R^2 with the paper's Fig. 7 (no human data needed)")
    p.add_argument("samples", nargs="+", help="samples.csv files from one LM (plus hand-crafted, and Human if you have it)")
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tol", type=float, default=0.05, help="a gap this small always counts as agreeing")
    p.add_argument("--out", help="CSV path (default outputs/analysis/paper_check.csv)")
    p.set_defaults(func=cmd_paper_check)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
