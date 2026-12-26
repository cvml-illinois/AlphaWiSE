"""Canonical vocabulary shared by every stage of the pipeline: one spelling per concept.

The renderers, the evaluators, and the configs all read the method list, the
retrieval-direction spellings, and the transfer-table row mapping from here. A renderer
that keyed a method differently from the checkpoint registry would render its rows as
dashes, so the code that writes such a name and the code that reads it both import this
module, and a disagreement is an ImportError or a KeyError instead of a silently empty row.

Vocabulary this module pins down:

* **method key**: the registry spelling of a run, for example ``alphawise_n_ewc``.
  A fused method is named after its two endpoints, plastic first. In the paper's
  notation those endpoints are ``theta_un`` and ``theta_reg``. ``un`` is the
  plastic endpoint, the one multiplied by alpha, and ``reg`` is the stability
  endpoint, weighted by ``1 - alpha``. The slot is a role, not a method. For example,
  LwF takes the ``un`` slot when it is paired with EWC.
* **direction**: a retrieval direction, ``a2t``, ``i2a``, or ``i2t``. The word
  never means anything else, and the forward/reverse axis is a class order.
* **class order**: ``forward`` or ``reverse``, the axis that selects the class
  partition and the phase-0 bootstrap a run trained under.
* **phase**: one training phase of the continual sequence. Phase 0 is the shared
  bootstrap, and phases 1 to 7 are the incremental phases.
"""

from __future__ import annotations

from typing import Sequence

#: Method key -> display label, in default table row order: the row order of Table 1 of the
#: paper, followed by the Table 2 objective rows. Artifact configs narrow and reorder this
#: via their ``methods:`` list. They never respell it. ``normal`` is N, the plain sequential
#: fine-tuning endpoint, a Table 1 row in its own right. Labels are plain text, and the LaTeX
#: renderer maps ``→`` and ``α`` to math.
METHOD_ORDER: tuple[tuple[str, str], ...] = (
    ("lwf", "LwF"),
    ("ewc", "EWC"),
    ("der", "DER"),
    ("icarl", "iCaRL"),
    ("cclip", "C-CLIP"),
    ("normal", "N"),
    # Merging rules applied to the N and EWC checkpoints. Task arithmetic uses the scaling
    # that the fitting loss selects, lambda 0.75.
    ("taskarith_n_ewc_l075", "Task arithmetic (N+EWC)"),
    ("ties_n_ewc", "TIES-Merging (N+EWC)"),
    ("fisher_n_ewc", "Fisher-weighted averaging (N+EWC)"),
    ("magmax_n_ewc", "MagMax (N+EWC)"),
    ("wiseft_n_ewc", "WiSE-FT (N+EWC)"),
    ("wiseft_n_lwf", "WiSE-FT (N+LwF)"),
    ("wiseft_n_icarl", "WiSE-FT (N+iCaRL)"),
    # One global coefficient fitted under the protocol of AlphaWiSE.
    ("wiseft_learned_n_ewc", "WiSE-FT, learned α (N+EWC)"),
    ("wiseft_learned_n_lwf", "WiSE-FT, learned α (N+LwF)"),
    ("wiseft_learned_n_icarl", "WiSE-FT, learned α (N+iCaRL)"),
    ("alphawise_n_ewc", "AlphaWiSE (N+EWC)"),
    ("alphawise_n_lwf", "AlphaWiSE (N+LwF)"),
    ("alphawise_n_icarl", "AlphaWiSE (N+iCaRL)"),
    # Table 2: the N+EWC pairing refitted under each coefficient objective.
    ("alphawise_n_ewc_obj_a2t", "AlphaWiSE, optimize on A→T"),
    ("alphawise_n_ewc_obj_i2a", "AlphaWiSE, optimize on I→A"),
    ("alphawise_n_ewc_obj_i2t", "AlphaWiSE, optimize on I→T"),
    ("alphawise_n_ewc_obj_joint", "AlphaWiSE, optimize jointly"),
)

METHOD_LABELS: dict[str, str] = dict(METHOD_ORDER)

#: Retrieval directions, in the published Table 1 column-group order.
DIRECTIONS: tuple[str, ...] = ("a2t", "i2a", "i2t")
DIRECTION_LABELS: dict[str, str] = {"a2t": "A→T", "i2a": "I→A", "i2t": "I→T"}
DIRECTION_LABELS_TEX: dict[str, str] = {
    "a2t": r"A$\rightarrow$T",
    "i2a": r"I$\rightarrow$A",
    "i2t": r"I$\rightarrow$T",
}

#: The forward/reverse axis. The registry is keyed by its values
#: (``checkpoints.registry.<class order>``).
CLASS_ORDERS: tuple[str, ...] = ("forward", "reverse")

#: Phase 0 is the shared bootstrap that every trajectory starts from. It is the baseline of
#: FWT and is never included in an Average.
BOOTSTRAP_PHASE: int = 0
#: The method key that trains phase 0 (``python -m alphawise.train --method bootstrap``)
#: and the registry key of its checkpoint, whose phase-0 rows are the FWT baseline.
BOOTSTRAP_METHOD: str = "bootstrap"

#: The file that a coefficient fit writes beside its fused checkpoint. In the main pipeline
#: ``fusion.output.alphas_filename`` names it, and the class-incremental benchmarks use this
#: name.
ALPHAS_FILE: str = "learned_alphas.pth"

#: The option with which a renderer or a summary takes a method beyond those of the paper.
METHOD_OPTION: str = "--method"

#: The option with which a user allows a command to replace a result that already exists.
OVERWRITE_OPTION: str = "--overwrite"
#: Set to 1, this environment variable turns the option on in every command that has it. A
#: command that starts other commands passes the option on through it, since a command
#: without the option would stop on an unknown argument.
OVERWRITE_VARIABLE: str = "ALPHAWISE_OVERWRITE"

#: The help of ``--set``, which every command that reads a configuration takes. It holds for
#: the dotted keys of the main pipeline and for the flat keys of the class-incremental drivers.
SET_HELP: str = (
    "override one key of the configuration (repeatable); the value is read as in a "
    "config file, and the keys are those the config files declare"
)

METRICS: tuple[str, ...] = ("r1", "map")
METRIC_LABELS: dict[str, str] = {"r1": "R@1", "map": "mAP"}

#: How a method's per-phase scores collapse into the results table.
AGGREGATIONS: tuple[str, ...] = ("avg", "last")
AGGREGATION_LABELS: dict[str, str] = {"avg": "Average", "last": "Last Phase"}


#: How many names a printed line lists before it counts the rest.
NAMES_LISTED: int = 10


def listed(names: Sequence[str]) -> str:
    """Return the first names of a list, followed by the count of the rest."""
    rest = len(names) - NAMES_LISTED
    return ", ".join(names[:NAMES_LISTED]) + (f" and {rest} more" if rest > 0 else "")


def metric_cols(directions: Sequence[str] = DIRECTIONS) -> tuple[str, ...]:
    """Return the per-cell metric columns that the evaluator writes, ``a2t_r1`` to ``i2t_map``."""
    return tuple(f"{direction}_{metric}" for direction in directions for metric in METRICS)


def table_cols(
    directions: Sequence[str] = DIRECTIONS, aggregations: Sequence[str] = AGGREGATIONS
) -> tuple[str, ...]:
    """Return the columns of the collapsed results table, ``a2t_avg_r1`` to ``i2t_last_map``."""
    return tuple(
        f"{direction}_{aggregation}_{metric}"
        for direction in directions
        for aggregation in aggregations
        for metric in METRICS
    )


#: Registry key -> (display method, variant) for the transfer table. The summarize
#: stage (``alphawise.eval.transfer``) writes these two columns into its measures CSV
#: and the renderer (``alphawise.analysis.tables``) requires them back, so the two
#: stages cannot drift. A key outside this mapping has no transfer-table row.
TRANSFER_DISPLAY: dict[str, tuple[str, str]] = {
    "ewc": ("EWC", "Base"),
    "icarl": ("iCaRL", "Base"),
    "lwf": ("LwF", "Base"),
    "alphawise_n_ewc": ("EWC", "+ AlphaWiSE"),
    "alphawise_n_icarl": ("iCaRL", "+ AlphaWiSE"),
    "alphawise_n_lwf": ("LwF", "+ AlphaWiSE"),
}
#: Row-block and row order of the rendered transfer table.
TRANSFER_METHODS: tuple[str, ...] = ("EWC", "iCaRL", "LwF")
TRANSFER_VARIANTS: tuple[str, ...] = ("Base", "+ AlphaWiSE")

#: Pairing -> method key of the fused run it produces. The pairing string is the
#: ``<plastic>_<stable>`` stem shared by the fusion overlay filename and the coefficient
#: files ``alphawise.analysis.alpha_profile`` reads. Its two halves are method keys, so
#: :func:`fusion_endpoints` reads a fused row's endpoints straight off it.
FUSION_PAIRS: dict[str, str] = {
    "normal_ewc": "alphawise_n_ewc",
    "normal_lwf": "alphawise_n_lwf",
    "normal_icarl": "alphawise_n_icarl",
}

#: Endpoint method keys of every fused method, ``(plastic, stable)``, from the pairing stem.
#: The plastic endpoint's method key is the stem's first half, ``normal`` for the N pairings.
FUSION_ENDPOINTS: dict[str, tuple[str, str]] = {
    # Every pairing stem holds an underscore, so the split returns two parts, a length that mypy
    # cannot see.
    method: tuple(pair.split("_", 1))  # type: ignore[misc]
    for pair, method in FUSION_PAIRS.items()
}


def fusion_endpoints(method: str) -> tuple[str, str] | None:
    """Return the ``(plastic, stable)`` endpoint keys of a fused method, or None for any other
    method."""
    return FUSION_ENDPOINTS.get(method)
