"""The class-balanced quota behind every exemplar draw of the class-incremental benchmarks."""

from __future__ import annotations


def balanced_quota(total: int, num_classes: int) -> list[int]:
    """Split ``total`` exemplars as evenly as possible over ``num_classes``.

    The remainder goes to the earliest classes, so the counts differ by at most one and the
    sum is exactly ``total``.
    """
    base, extra = divmod(total, num_classes)
    return [base + (1 if i < extra else 0) for i in range(num_classes)]
