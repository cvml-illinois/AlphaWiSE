"""Tensor-wise interpolation of two state dicts, with no model knowledge.

This is the portable half of AlphaWiSE. Everything the method contributes is the blend
below, and it consumes plain name-to-tensor mappings, so it applies to any two
checkpoints of the same architecture, from this repository or not. Nothing here imports
the data pipeline, the trainers, the evaluation harness, or AudioCLIP.
:class:`TensorWiseBlend` makes the blend fittable for any ``nn.Module``, and the AudioCLIP
wrapper :class:`alphawise.fusion.core.TensorWiseInterpolation` builds on it rather than
reimplementing it.

Role convention, from Eq. 1 of the paper: ``state_dict_a`` is ``theta_un``, the plastic
endpoint, the one alpha multiplies, and ``state_dict_b`` is ``theta_reg``, the stability
endpoint, weighted by ``1 - alpha``. The slot is a role, not a method. Whichever
checkpoint should pull the blend toward new behavior goes first, even when that
checkpoint was itself trained with a regularizer.

Applying the method to your own model is two calls. The coefficients are named over the
parameters of the model, so that its buffers pass through from the second state dict
unblended::

    import torch
    from alphawise.fusion import blend

    finetuned = torch.load("finetuned.pt", map_location="cpu")
    merged = blend(finetuned, torch.load("original.pt", map_location="cpu"),
                   alphas={name: 0.6 for name, _ in model.named_parameters()})
    model.load_state_dict(merged)

Fitting one coefficient per parameter tensor on your own data and loss::

    import torch
    from alphawise.fusion import TensorWiseBlend

    finetuned = torch.load("finetuned.pt", map_location="cpu")
    regularized = torch.load("regularized.pt", map_location="cpu")
    fused = TensorWiseBlend(MyNet(), finetuned, regularized)
    optimizer = torch.optim.Adam(fused.beta.parameters(), lr=1e-3)
    for inputs, targets in loader:
        loss = loss_fn(fused(inputs), targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    torch.save(fused.materialize(), "fused.pt")
"""

from __future__ import annotations

import copy
import math
from typing import Any, Callable, Container, Iterable, Mapping, Optional, Self, Sequence, Union

import torch
import torch.nn as nn
from torch import Tensor
from torch.func import functional_call

from ..utils.checks import KeyStop, ValueStop

Alpha = Union[float, Tensor]

#: ParameterDict keys cannot contain ".", so "#" stands in for it. ``learned_alphas.pth``
#: stores the beta logits under these keys, so the encoding is part of that file format.
_KEY_SEP = "#"


def encode_name(key: str) -> str:
    """Return the key of ``beta`` and of the coefficient file for a parameter name."""
    return key.replace(".", _KEY_SEP)


def decode_name(key: str) -> str:
    """Return the parameter name that a coefficient key stands for."""
    return key.replace(_KEY_SEP, ".")


def blend(
    state_dict_a: Mapping[str, Tensor],
    state_dict_b: Mapping[str, Tensor],
    alphas: Mapping[str, Alpha],
) -> dict[str, Tensor]:
    """Return ``alpha * a + (1 - alpha) * b`` per tensor, one coefficient per name in ``alphas``.

    Entries of ``state_dict_b`` that ``alphas`` does not name (buffers, usually) pass
    through unblended, so the result is a complete state dict for the shared
    architecture. Tensor coefficients keep their autograd graph, which is what lets the
    coefficients be fitted by gradient descent through this function. A coefficient outside
    [0, 1] is not refused and extrapolates beyond one of the endpoints.
    """
    for name in alphas:
        if name not in state_dict_a or name not in state_dict_b:
            raise KeyStop(
                f"alphas names {name!r}, which is absent from a state dict. Both endpoints "
                f"must hold every name in alphas, and the coefficient keys write each '.' of a "
                f"parameter name as {_KEY_SEP!r}, so a parameter whose name contains "
                f"{_KEY_SEP!r} is read back under another name. Rename such a parameter."
            )
        if state_dict_a[name].shape != state_dict_b[name].shape:
            raise ValueError(
                f"{name!r} differs in shape between the endpoints: "
                f"{tuple(state_dict_a[name].shape)} vs {tuple(state_dict_b[name].shape)}"
            )
    blended = {
        name: alpha * state_dict_a[name] + (1.0 - alpha) * state_dict_b[name]
        for name, alpha in alphas.items()
    }
    return {name: blended.get(name, value) for name, value in state_dict_b.items()}


def sigmoid_alphas(beta: Mapping[str, Alpha]) -> dict[str, Tensor]:
    """Return bounded coefficients from unbounded logits: ``alpha = sigmoid(beta)`` per name.

    This is the paper's beta parameterization. Fitting happens in logit space, so the
    coefficients that reach :func:`blend` stay inside [0, 1] by construction.
    The result is differentiable when the logits are tensors.
    """
    return {name: torch.sigmoid(torch.as_tensor(value)) for name, value in beta.items()}


def coefficient_report(
    alphas: Mapping[str, Alpha], branch_of: Callable[[str], str], branches: Iterable[str]
) -> dict[str, dict[str, float]]:
    """Return the count, mean, standard deviation, minimum, and maximum of the coefficients, per
    branch and over all of them.

    ``branch_of`` maps a parameter name to its branch, and every coefficient is counted in
    exactly one. Each of ``branches`` is reported, with zeros when it holds no parameter
    tensor. A branch that ``branch_of`` returns beyond them is reported after them when it
    holds one, so a name that belongs to none of ``branches`` is never counted in another.
    """
    per_branch: dict[str, list[float]] = {branch: [] for branch in branches}
    for name, alpha in alphas.items():
        per_branch.setdefault(branch_of(name), []).append(float(alpha))

    def describe(values: Sequence[float]) -> dict[str, float]:
        if not values:
            return {"count": 0, "mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
        tensor = torch.tensor(values)
        return {
            "count": len(values),
            "mean": float(tensor.mean()),
            "std": float(tensor.std(unbiased=False)),
            "min": float(tensor.min()),
            "max": float(tensor.max()),
        }

    report = {branch: describe(values) for branch, values in per_branch.items()}
    report["all"] = describe([a for values in per_branch.values() for a in values])
    return report


def _parameter_shapes(model: nn.Module) -> dict[str, tuple[int, ...]]:
    """Return the shape of every parameter tensor of ``model``, keyed by name.

    Raise a ``ValueError`` for a model without a parameter, which has no coefficient to fit.
    """
    shapes = {name: tuple(param.shape) for name, param in model.named_parameters()}
    if not shapes:
        raise ValueError("the model has no parameter tensor, so there is no coefficient to fit")
    return shapes


def _check_untied(model: nn.Module, buffers: Mapping[str, Tensor]) -> None:
    """Raise for a model whose state dict lists one parameter tensor or one buffer under two
    names. ``buffers`` are its buffers under every name.

    One coefficient would cover the first name of a parameter only, so the two copies would
    leave the blend with different values. The forward takes one tensor for a buffer, and
    the endpoint would pass it one per name. A buffer kept out of the state dict is never
    passed, so it may be shared.
    """
    in_state_dict = model.state_dict().keys()
    for kind, named, holds in (
        (
            "parameter tensor",
            model.named_parameters(remove_duplicate=False),
            "one coefficient per parameter name",
        ),
        ("buffer", buffers.items(), "one tensor per buffer name"),
    ):
        names_of: dict[int, list[str]] = {}
        for name, tensor in named:
            if name in in_state_dict:
                names_of.setdefault(id(tensor), []).append(name)
        tied = [name for names in names_of.values() for name in names[1:]]
        if tied:
            raise ValueError(
                f"the model registers a {kind} under more than one name ({tied[:5]} repeat a "
                f"tensor listed before them); the blend holds {holds}, so give each name a "
                "tensor of its own before building it"
            )


def _check_endpoints(
    expected: Mapping[str, Tensor],
    buffers: Mapping[str, Tensor],
    state_dict_un: Mapping[str, Tensor],
    state_dict_reg: Mapping[str, Tensor],
) -> None:
    """Raise unless both endpoints hold every tensor of ``expected``, the state dict of the
    model, with its shape and dtype, and nothing that is neither a parameter nor a buffer of
    the model.

    A buffer of the state dict counts like a parameter. One that an endpoint lacks would be
    taken from the caller's module, which is neither endpoint, and would be absent from what
    ``materialize()`` returns. An endpoint of another dtype than the model would blend into
    that dtype and fail in the forward.
    """
    known = set(expected) | set(buffers)
    problems, other_names, other_dtype = [], False, False
    for role, state in (("state_dict_un", state_dict_un), ("state_dict_reg", state_dict_reg)):
        held = [(name, tensor) for name, tensor in expected.items() if name in state]
        missing = [name for name in expected if name not in state]
        mismatched = [name for name, tensor in held if state[name].shape != tensor.shape]
        retyped = [name for name, tensor in held if state[name].dtype != tensor.dtype]
        unknown = [name for name in state if name not in known]
        if missing:
            problems.append(f"missing from {role}: {missing[:5]}")
        if mismatched:
            problems.append(f"shape differs from the model's in {role}: {mismatched[:5]}")
        if retyped:
            first = retyped[0]
            problems.append(
                f"dtype differs from the model's in {role}: {retyped[:5]} "
                f"({state[first].dtype} where the model holds {expected[first].dtype})"
            )
        if unknown:
            problems.append(
                f"in {role} but neither a parameter nor a buffer of the model: {unknown[:5]}"
            )
        other_names = other_names or bool(missing or unknown)
        other_dtype = other_dtype or bool(retyped)
    if problems:
        cast = (
            ". Cast the endpoint or the model, so that both hold one dtype" if other_dtype else ""
        )
        unwrap = (
            ". Pass each endpoint as the plain state dict of the model, as "
            "model.state_dict() returns it, unwrapped from an entry such as 'state_dict' "
            "and without a prefix such as 'module.' on its keys"
            if other_names
            else ""
        )
        raise ValueStop(
            "the endpoints do not match the model's parameters: "
            + ", ".join(problems)
            + cast
            + unwrap
            + "."
        )


def _initial_logit(init_alpha: float) -> float:
    """Return the logit of ``init_alpha``, or raise a ``ValueStop`` for a start outside (0, 1).

    Every coefficient starts from this logit. The coefficient the blend holds is the float32
    sigmoid of the logit, so that value is checked and not the argument. A start that rounds
    to 0 or 1 there would put every coefficient on an endpoint, where the gradient of its
    logit is zero and no fit moves it.
    """
    if not 0.0 < init_alpha < 1.0:
        raise ValueStop(f"init_alpha must lie in (0, 1), got {init_alpha}")
    logit = math.log(init_alpha / (1.0 - init_alpha))
    coefficient = float(torch.sigmoid(torch.tensor(logit)))
    if not 0.0 < coefficient < 1.0:
        raise ValueStop(
            f"init_alpha is {init_alpha!r}, which the blend holds as the float32 coefficient "
            f"{coefficient:g}: there the gradient of every logit is zero and no fit moves "
            f"it, so choose a start farther from {coefficient:g}"
        )
    return logit


def _frozen(
    state_dict: Mapping[str, Tensor], parameters: Container[str], device: torch.device
) -> dict[str, Tensor]:
    """Return an endpoint as the blend holds it: on ``device`` and detached from any graph.

    A parameter keeps the caller's storage when it is on ``device`` already, since the blend
    only reads it. Every other entry is copied, because a forward in training mode updates
    buffers such as BatchNorm running statistics in place.
    """
    return {
        name: tensor.detach().to(device, copy=name not in parameters)
        for name, tensor in state_dict.items()
    }


class TensorWiseBlend(nn.Module):
    """Eq. 1 for any module: one fittable coefficient per parameter tensor of ``model``.

    ``state_dict_un`` is the plastic endpoint, the one alpha multiplies, and
    ``state_dict_reg`` the stability endpoint, weighted by ``1 - alpha``. Both must hold
    every tensor of the state dict of ``model``, parameters and buffers, with its shape and
    dtype, and no entry that is neither a parameter nor a buffer of it. The logits in
    ``beta``, one per entry of ``model.named_parameters()``, are the only trainable tensors,
    and every coefficient starts at ``init_alpha``. ``model`` itself is never modified,
    because the blend runs through a frozen copy of it, and both endpoints stay frozen. No
    gradient reaches them, and the blend never writes to the caller's tensors. Their
    parameters are read in place and not copied, so they must not be changed while the blend
    is in use.

    Entries of ``state_dict_reg`` that are not parameters, buffers such as BatchNorm running
    statistics, pass through unblended, from copies the blend owns. A module whose forward
    updates its buffers in training mode updates those copies during a fit, and
    ``materialize()`` returns them in their state at that time.

    A model without a parameter, and a model whose state dict lists one parameter tensor or
    one buffer under two names, raise a ``ValueError`` at construction.

    For an endpoint in a checkpoint file, ``strip_prefixes(model_state_of(load_blob(path)))``
    of :mod:`alphawise.utils.checkpoint` returns its state dict without the prefix of a wrapper.

    ``expected_count``, when given, is the number of parameter tensors the caller expects,
    which catches endpoints of another architecture. Every tensor is placed on ``device``
    at construction, by default the device of ``model``. ``.to()``, ``.cuda()``, and the
    dtype casts then move the endpoints with the module. The endpoints are not part of
    ``state_dict()``, which holds the logits and the frozen copy of ``model``.
    """

    def __init__(
        self,
        model: nn.Module,
        state_dict_un: Mapping[str, Tensor],
        state_dict_reg: Mapping[str, Tensor],
        *,
        init_alpha: float = 0.5,
        expected_count: Optional[int] = None,
        device: Optional[Union[torch.device, str, int]] = None,
    ):
        super().__init__()
        logit = _initial_logit(init_alpha)
        shapes = _parameter_shapes(model)
        buffers = dict(model.named_buffers(remove_duplicate=False))
        _check_untied(model, buffers)
        _check_endpoints(model.state_dict(), buffers, state_dict_un, state_dict_reg)
        if expected_count is not None and len(shapes) != expected_count:
            raise ValueStop(
                f"{len(shapes)} coefficients, expected {expected_count}. The blend holds one "
                f"coefficient per parameter tensor of the model, so expected_count must equal "
                f"the number of those tensors. For a model with another number, pass "
                f"expected_count=None, or set fusion.expected_coefficients to null, the key "
                f"that the fit takes it from."
            )
        device = torch.device(device if device is not None else next(model.parameters()).device)

        # functional_call needs a module to carry the graph. That module never holds blended values.
        self.base = copy.deepcopy(model).to(device).requires_grad_(False)
        self.state_dict_un = _frozen(state_dict_un, shapes, device)
        self.state_dict_reg = _frozen(state_dict_reg, shapes, device)

        self.beta = nn.ParameterDict(
            {encode_name(name): nn.Parameter(torch.tensor(logit, device=device)) for name in shapes}
        )

    @property
    def device(self) -> torch.device:
        """Where the coefficients are, and with them every tensor of the blend."""
        # torch types the values of a ParameterDict as Any.
        return next(iter(self.beta.values())).device  # type: ignore[no-any-return]

    def _apply(self, fn: Callable[[Tensor], Tensor], *args: Any, **kwargs: Any) -> Self:
        # The endpoints are plain dicts, kept out of state_dict(), so the traversal of
        # nn.Module does not reach them, and .to(), .cuda(), and the dtype casts are applied here.
        # torch does not annotate Module._apply.
        super()._apply(fn, *args, **kwargs)  # type: ignore[no-untyped-call]
        self.state_dict_un = {name: fn(tensor) for name, tensor in self.state_dict_un.items()}
        self.state_dict_reg = {name: fn(tensor) for name, tensor in self.state_dict_reg.items()}
        return self

    def num_coefficients(self) -> int:
        return len(self.beta)

    def alphas(self) -> dict[str, Tensor]:
        """Return the interpolation coefficients, keyed by parameter name."""
        return sigmoid_alphas({decode_name(name): logit for name, logit in self.beta.items()})

    def blended(self) -> dict[str, Tensor]:
        """Apply Eq. 1 through :func:`blend` and return the blended parameters plus the
        passthrough entries of ``state_dict_reg``. The result is differentiable in ``beta``."""
        return blend(self.state_dict_un, self.state_dict_reg, self.alphas())

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Run the model's forward on the blended tensors, without materializing them.

        ``functional_call`` substitutes the blend into ``base`` for one call, so the graph
        reaches ``beta`` while ``base`` keeps its own frozen values.
        """
        return functional_call(self.base, self.blended(), args, kwargs)

    @torch.no_grad()
    def materialize(self) -> dict[str, Tensor]:
        """Return a standalone state dict: the blended parameters plus the passthrough entries."""
        return {name: tensor.detach().clone() for name, tensor in self.blended().items()}
