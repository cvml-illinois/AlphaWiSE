"""The global batch size splits evenly over the ranks, in the one place the trainer splits it.

python tests/library/test_batch_split.py      (or: python -m pytest tests)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from alphawise.utils.dist import split_batch, world_size  # noqa: E402


def test_split_batch():
    assert split_batch(192, 1) == 192
    assert split_batch(192, 4) == 48
    try:
        split_batch(192, 5)
    except ValueError as error:
        assert "batch size 192 does not split evenly over 5 ranks" in str(error)
        return
    raise AssertionError("a batch size the rank count does not divide must be an error")


def test_world_size_without_process_group():
    assert world_size() == 1


if __name__ == "__main__":
    test_split_batch()
    test_world_size_without_process_group()
    print(
        "batch split OK: 192 per rank on 1 rank, 48 per rank on 4 ranks, "
        "192 over 5 ranks rejected, world size 1 without a process group"
    )
