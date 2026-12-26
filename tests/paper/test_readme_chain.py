"""The README chain at the paper's configuration, traced through the commands' own code: each
step reads exactly what the steps before it wrote (tests/support.py, trace).

    python -m alphawise.train --method bootstrap --class-order forward
    python -m alphawise.train --method normal --class-order forward
    python -m alphawise.train --method ewc --class-order forward
    python -m alphawise.fusion.fit --config configs/fusion/normal_ewc.yaml \\
        --out-dir checkpoints/alphawise_n_ewc_forward
    python -m alphawise.eval.runner --config configs/checkpoints/registry_840.yaml \\
        --method bootstrap --method normal --method ewc --method alphawise_n_ewc \\
        --class-order forward --out results/runs/n_ewc_forward.csv

    python tests/paper/test_readme_chain.py      (-v prints every pair; or: python -m pytest tests)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from support import print_trace, trace  # noqa: E402


def test_readme_chain():
    broken = [row for row in trace() if not row[-1]]
    assert not broken, broken


if __name__ == "__main__":
    rows = trace()
    broken = print_trace(rows, "-v" in sys.argv[1:])
    print(f"{len(rows) - broken} of {len(rows)} reader paths equal the writer paths")
    raise SystemExit(1 if broken else 0)
