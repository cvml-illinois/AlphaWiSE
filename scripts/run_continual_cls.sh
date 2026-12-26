#!/usr/bin/env bash
# The class-incremental CLIP benchmark, end to end, for one benchmark.
#
# Prerequisites (run once):
#   python scripts/fetch_assets.py ViT-B-16.pt  # backbone into ${ALPHAWISE_ASSETS:-assets}
#   CIFAR-100:  the python pickles train, test, meta at <data_root>/cifar100/cifar-100-python/
#   ImageNet-R: <data_root>/imagenet-r/imagenet-r/<wnid>/*.jpg plus the class list
#               <data_root>/imagenet-r/wnid_to_name.txt ("wnid<TAB>class name" per line)
#
# Then (checkpoints are five ViT-B/16 models per task, so point ALPHAWISE_RESULTS at a
# filesystem with space, or pass the two roots as positional arguments):
#   bash scripts/run_continual_cls.sh cifar100|imagenet_r [data_root] [output_root]
#
# Each numbered stage is an independent command; run stages 1 and 2 on two GPUs in parallel,
# or re-run any single stage. `python -m alphawise.continual_cls run` does the same in one
# process. A stage stops before it replaces a result of an earlier run: continue an
# interrupted stage by naming the tasks that are missing (--tasks), or re-run it with
# --overwrite after the stage name (ALPHAWISE_OVERWRITE=1 turns the option on for every
# stage of this script).
#
# The ViT-L/14 block of Table 5 of the paper: fetch the backbone with
# `python scripts/fetch_assets.py ViT-L-14.pt`, then run every stage with two more overrides,
# for example in one process:
#   python -m alphawise.continual_cls --config configs/continual_cls_cifar100.yaml \
#     --set backbone_checkpoint=${ALPHAWISE_ASSETS:-assets}/ViT-L-14.pt --set num_workers=14 \
#     --set data_root=<data_root> --set output_root=<output_root> run
#
# PYTHON names the interpreter of every stage, python by default.

set -euo pipefail
BENCH="${1:?usage: run_continual_cls.sh cifar100|imagenet_r [data_root] [output_root]}"
DATA_ROOT="${2:-${ALPHAWISE_DATA_ROOT:-data}/continual_cls}"
OUT="${3:-${ALPHAWISE_RESULTS:-results}/continual_cls_${BENCH}}"
CFG="configs/continual_cls_${BENCH}.yaml"
COMMON=(--config "$CFG" --set "data_root=$DATA_ROOT" --set "output_root=$OUT")
PY=("${PYTHON:-python}" -m alphawise.continual_cls)

echo "== 1. Sequential fine-tuning (theta_FT) over the task sequence =="
"${PY[@]}" "${COMMON[@]}" train --method ft

echo "== 2. EWC trajectory (theta_EWC): same order, batches and seed, EWC penalty only =="
"${PY[@]}" "${COMMON[@]}" train --method ewc

echo "== 3. Fixed alpha=0.5 blend (WiSE-FT) and MagMax selection, every task =="
"${PY[@]}" "${COMMON[@]}" merge

echo "== 4. Learned coefficients at every task: AlphaWiSE per tensor =="
"${PY[@]}" "${COMMON[@]}" fit

echo "== 5. Evaluate every method after every task over the classes seen so far =="
"${PY[@]}" "${COMMON[@]}" evaluate

echo "== 6. Summary: last and avg per method =="
"${PY[@]}" "${COMMON[@]}" summarize

echo "done. See $OUT/summary.md and $OUT/results.csv"
