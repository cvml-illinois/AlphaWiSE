#!/usr/bin/env bash
# The class-incremental audio benchmark, end to end, on one corpus.
#
# Prerequisites (run once):
#   python scripts/fetch_assets.py                     # backbone assets into ${ALPHAWISE_ASSETS:-assets}
#   the paper's phase-0 bootstrap at ${ALPHAWISE_BOOTSTRAP:-checkpoints/bootstrap}/forward/phase_0/,
#     trained by: python -m alphawise.train --method bootstrap --class-order forward
#   the official archive unpacked under ${ALPHAWISE_DATA_ROOT:-data}/continual_audio/:
#     urbansound8k/UrbanSound8K/    (audio/fold*/, metadata/UrbanSound8K.csv)
#
# Then:
#   bash scripts/run_continual_audio.sh urbansound8k [data_root] [output_root]
#
# The roots come from ALPHAWISE_DATA_ROOT and ALPHAWISE_RESULTS and the bootstrap from
# ALPHAWISE_BOOTSTRAP (falling back to ALPHAWISE_CHECKPOINTS/bootstrap), as for the rest
# of the pipeline. Each numbered stage is an independent command; run the two
# trajectories by hand on two GPUs, or rerun any single stage. A stage stops before it
# replaces a result of an earlier run: continue an interrupted stage by naming the sessions
# that are missing (--tasks), or rerun it with --overwrite after the stage name
# (ALPHAWISE_OVERWRITE=1 turns the option on for every stage of this script).
#
# PYTHON names the interpreter of every stage, python by default.

set -euo pipefail
BENCHMARK="${1:?usage: run_continual_audio.sh urbansound8k [data_root] [output_root]}"
DATA_ROOT="${2:-${ALPHAWISE_DATA_ROOT:-data}/continual_audio}"
OUT="${3:-${ALPHAWISE_RESULTS:-results}/continual_audio_${BENCHMARK}}"
INIT="${ALPHAWISE_BOOTSTRAP:-${ALPHAWISE_CHECKPOINTS:-checkpoints}/bootstrap}/forward/phase_0/model_weights_epoch_30.pth"
CFG="configs/continual_audio_${BENCHMARK}.yaml"
COMMON=(--config "$CFG" --set "data_root=$DATA_ROOT" --set "output_root=$OUT" --set "init_checkpoint=$INIT")
PY=("${PYTHON:-python}" -m alphawise.continual_audio)

echo "== 1. Sequential fine-tuning (ft), every session =="
"${PY[@]}" "${COMMON[@]}" train --method ft

echo "== 2. EWC trajectory (ewc), same sessions, same seed =="
"${PY[@]}" "${COMMON[@]}" train --method ewc

echo "== 3. Data-free merges of the two, every session: wiseft (alpha 0.5) and MagMax selection =="
"${PY[@]}" "${COMMON[@]}" merge

echo "== 4. Fitted coefficients, every session: AlphaWiSE per tensor =="
"${PY[@]}" "${COMMON[@]}" fit

echo "== 5. Zero-shot audio-to-text accuracy over the seen classes, every method and session =="
"${PY[@]}" "${COMMON[@]}" evaluate

echo "== 6. Summary: last and avg per method =="
"${PY[@]}" "${COMMON[@]}" summarize

echo "done. See $OUT/summary.md and $OUT/results.csv"
