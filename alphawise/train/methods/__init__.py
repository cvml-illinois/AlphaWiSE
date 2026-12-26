"""The continual-learning methods, one small class each.

Every method plugs into :func:`alphawise.train.loop.run_phase`, and none of them contains
a training loop.
"""

from typing import Any

from ...utils.checks import ValueStop
from .base import Batch, ContinualMethod, PhaseContext, StepOutput
from .cclip import CCLIPMethod
from .der import DERMethod
from .ewc import EWCMethod
from .icarl import ICaRLMethod
from .lwf import LwFMethod
from .normal import NormalMethod

_METHODS = {
    "normal": NormalMethod,
    "ewc": EWCMethod,
    "lwf": LwFMethod,
    "icarl": ICaRLMethod,
    "der": DERMethod,
    "cclip": CCLIPMethod,
}


def build_method(name: str, **kwargs: Any) -> ContinualMethod:
    """Construct the method registered under ``name``."""
    if name not in _METHODS:
        raise ValueStop(
            f"unknown method {name!r}. The registered methods are "
            f"{', '.join(sorted(_METHODS))}. Set method.name in the method file "
            f"to one of them."
        )
    return _METHODS[name](**kwargs)


__all__ = [
    "Batch",
    "ContinualMethod",
    "PhaseContext",
    "StepOutput",
    "CCLIPMethod",
    "DERMethod",
    "EWCMethod",
    "ICaRLMethod",
    "LwFMethod",
    "NormalMethod",
    "build_method",
]
