#!/usr/bin/env bash
# End-to-end smoke test: the whole pipeline on a generated synthetic corpus.
#
# Checks statically that the README commands chain, then generates a corpus with the same
# on-disk shape as AudioSet, trains the phase-0 bootstrap and two trajectories briefly,
# fuses, evaluates, renders the tables, and checks that every stage produced the files it
# declares. Needs the three assets in assets/ (see assets/README.md), no GPU, no AudioSet,
# and no external checkpoints. This is the check to run first on a new machine.
#
#   bash tests/smoke.sh            # or: make smoke
#   PYTHON=.venv/bin/python bash tests/smoke.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-python}

echo "=== import sanity ==="
"$PYTHON" - <<'PY'
import alphawise, alphawise.naming, alphawise.fusion.blend, alphawise.config
print("alphawise imports OK")
PY

echo "=== library tests, then the tests of the paper's configuration, statically ==="
for test in tests/library/test_*.py; do "$PYTHON" "$test"; done
echo "These tests pin the paper's configuration. A failure after a deliberate change of that configuration is expected."
for test in tests/paper/test_*.py; do "$PYTHON" "$test"; done

echo "=== every artifact's commands parse (no step drift) ==="
"$PYTHON" experiments/paper/reproduce.py --all --dry-run

echo "=== smoke artifact: generate, train, fuse, evaluate, render ==="
"$PYTHON" experiments/paper/reproduce.py --artifact smoke --verify

echo "=== smoke OK ==="
