#!/bin/bash
# Every step of the experiment for one model. Called by run_all.sbatch and run_all_qwen4.sbatch.
#   steps.sh "<how to run polite>" "<backend and model options>" [extra options for msa and lm]
# Replies are cached, so rerunning after an interruption continues where it stopped.
set -euo pipefail
# Everything is inside main, which bash reads in full before running. Otherwise editing this
# file (e.g. a git pull) while a job runs it makes bash lose its place and skip steps.
main() {
  # Outputs go to $POLITE_OUTPUTS (default outputs/), e.g. POLITE_OUTPUTS=outputs/test-qwen4 for a test.
  # `uv run` would re-sync the shared environment before every step, removing packages another
  # job needs (the Qwen4 job has no local vLLM). The job script syncs once; steps never do.
  P="${1/uv run /uv run --no-sync }"; M="$2"; shift 2
  O="${POLITE_OUTPUTS:-outputs}"
  step() { echo "STEP $* $(date)"; }

  # MSA with held-out worked examples, at both description levels
  $P msa --examples held-out $M "$@";                          step msa-held-out
  $P msa --examples held-out --description explicit $M "$@";   step msa-held-out-explicit
  # The 2016 model with the LM choosing its parameters
  $P lm rsa $M "$@";                                           step lm-rsa
  # Direct and chain-of-thought answers, at both description levels
  for kind in direct cot; do
    $P lm $kind $M "$@";                                       step lm-$kind
    $P lm $kind --description explicit $M "$@";                step lm-$kind-explicit
  done

  D=$($P model-dir $M)
  RUNS=($O/msa-held-out/$D $O/msa-held-out-explicit/$D)
  $P status "${RUNS[@]}"
  [ -f $O/rsa/samples.csv ] || $P rsa
  # Yoon et al.'s model, fit to people, is the only fitted reference. What the programs contain is
  # explored afterwards, without predefined categories; no labelling or extensions run here.
  $P analyze $O/rsa/samples.csv $O/msa-held-out/$D/samples.csv $O/msa-held-out-explicit/$D/samples.csv \
    $O/lm-*/$D/samples.csv --out $O/analysis/$D
  step analyze
  # Secondary, added after seeing the programs: only programs whose answer depends on the speaker's word
  $P word-swap "${RUNS[@]}"
  $P analyze $O/rsa/samples.csv "${RUNS[@]/%//samples.csv}" "${RUNS[@]/%//samples_uses_word.csv}" \
    $O/lm-rsa/$D/samples.csv --out $O/analysis/$D/uses-word
  step analyze-uses-word
}
main "$@"
exit
