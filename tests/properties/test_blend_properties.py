"""Properties of the tensor-wise blend (:mod:`alphawise.fusion.blend`) on generated tensors.

Every expected value is computed from the generated input by a rule of its own, in exact
fractions or in double precision. No entry is infinite or NaN, because zero times such an entry is
NaN and a coefficient of 0 or 1 then returns neither endpoint.
"""

import copy
import math
from fractions import Fraction

import numpy as np
import pytest
import torch
from torch import nn
from torch.func import functional_call

from alphawise.fusion.blend import (
    _KEY_SEP,
    TensorWiseBlend,
    decode_name,
    encode_name,
    _initial_logit,
    blend,
    sigmoid_alphas,
)
from alphawise.utils.checks import KeyStop, ValueStop

pytest.importorskip("hypothesis")

from hypothesis import example, given  # noqa: E402
from hypothesis import strategies as st  # noqa: E402
from hypothesis.extra import numpy as hnp  # noqa: E402

FLOAT32 = torch.finfo(torch.float32)
#: The bits of a float32 significand. The distance from 1 to the next float32 is 2 ** (1 - bits).
SIGNIFICAND_BITS = 1 - round(math.log2(FLOAT32.eps))
SMALLEST_SUBNORMAL = FLOAT32.smallest_normal * FLOAT32.eps
#: The tolerance of the published check of Eq. 4, `check_gradient_identity` in
#: experiments/analysis/verify_theory.py.
EQUATION_4_TOLERANCE = 1e-6

SHAPES = hnp.array_shapes(min_dims=0, max_dims=3, max_side=3)
FINITE = st.floats(width=32, allow_nan=False, allow_infinity=False)
MODERATE = st.floats(-2, 2)
#: Names as a model writes them, its modules joined by dots.
NAMES = st.lists(
    st.sampled_from(["encoder", "block", "0", "1", "weight", "bias"]), min_size=1, max_size=3
).map(".".join)


def tensors(shape, entries, dtype=np.float32):
    return hnp.arrays(dtype, shape, elements=entries).map(torch.from_numpy)


def endpoints(entries):
    """Return a strategy for two tensors of one shape."""
    return SHAPES.flatmap(lambda shape: st.tuples(tensors(shape, entries), tensors(shape, entries)))


def same_bits(one, other):
    return one.numpy().tobytes() == other.numpy().tobytes()


@given(endpoints(FINITE), st.sampled_from([float, torch.tensor]))
def test_coefficients_of_one_and_zero_return_the_endpoints(pair, number):
    """A coefficient of 1 returns the plastic endpoint and a coefficient of 0 the stability
    endpoint, whether it is a number or a tensor."""
    first, second = pair
    assert torch.equal(blend({"w": first}, {"w": second}, {"w": number(1.0)})["w"], first)
    assert torch.equal(blend({"w": first}, {"w": second}, {"w": number(0.0)})["w"], second)


@st.composite
def dyadic_blends(draw):
    """Draw two tensors of whole numbers and a coefficient ``k / steps``, small enough that float32
    holds every product and every sum of the blend exactly."""
    bits = draw(st.integers(0, SIGNIFICAND_BITS))
    largest = 2 ** draw(st.integers(0, SIGNIFICAND_BITS - bits))
    pair = draw(endpoints(st.integers(-largest, largest)))
    return pair, draw(st.integers(0, 2**bits)), 2**bits


@given(dyadic_blends())
def test_blend_without_rounding_is_the_weighted_mean(case):
    """Where float32 rounds nothing, the blend is exactly the weighted mean of Eq. 1, lies between
    the endpoints, and stays the same when the endpoints and their weights are swapped."""
    (first, second), k, steps = case
    mixed = blend({"w": first}, {"w": second}, {"w": k / steps})["w"]
    exact = [
        Fraction(k * int(a) + (steps - k) * int(b), steps)
        for a, b in zip(first.flatten().tolist(), second.flatten().tolist())
    ]
    assert [Fraction(entry) for entry in mixed.flatten().tolist()] == exact
    assert (torch.minimum(first, second) <= mixed).all()
    assert (mixed <= torch.maximum(first, second)).all()
    assert torch.equal(blend({"w": second}, {"w": first}, {"w": 1 - k / steps})["w"], mixed)


@given(
    endpoints(st.floats(-FLOAT32.max / 2, FLOAT32.max / 2, width=32)),
    st.floats(0, 1),
    st.sampled_from([float, torch.tensor]),
)
def test_rounding_of_the_blend_is_bounded(pair, alpha, number):
    """For any weights in float32, the blend differs from Eq. 1 by no more than the rounding of
    its few operations.

    At most three roundings of half an ``eps`` apply, each relative to the larger endpoint: the
    coefficient or its complement, a product, and the sum. They add up to 1.5 ``eps`` at first
    order, and 2 ``eps`` is the next whole multiple. Each of the two products can also lose half
    a subnormal. Beyond half of the largest float32 the sum could overflow, so no larger entry is
    generated.
    """
    first, second = pair
    coefficient = number(alpha)
    mixed = blend({"w": first}, {"w": second}, {"w": coefficient})["w"]
    alpha = float(coefficient)
    exact = alpha * first.double() + (1 - alpha) * second.double()
    larger = torch.maximum(first.abs(), second.abs()).double()
    bound = 2 * FLOAT32.eps * larger + 2 * SMALLEST_SUBNORMAL
    assert ((mixed.double() - exact).abs() <= bound).all()


@st.composite
def state_dicts(draw):
    """Draw two state dicts and the coefficients of some of the names they share. Other names are
    shared without a coefficient, as buffers are, or stand in one of the two only."""
    kinds = ("with coefficient", "without coefficient", "first only", "second only")
    kind_of = draw(st.dictionaries(NAMES, st.sampled_from(kinds), min_size=1, max_size=6))
    first, second, alphas = {}, {}, {}
    for name in draw(st.permutations(list(kind_of))):
        first[name], second[name] = draw(endpoints(FINITE))
        if kind_of[name] == "with coefficient":
            alphas[name] = draw(st.floats(0, 1))
        elif kind_of[name] == "first only":
            del second[name]
        elif kind_of[name] == "second only":
            del first[name]
    names = draw(st.permutations(list(first)))
    return {name: first[name] for name in names}, second, alphas


@given(state_dicts())
def test_blend_returns_a_complete_state_dict(case):
    """The result loads into the model as it is: it holds the names of the stability endpoint in
    their order, and a tensor without a coefficient is the one of that endpoint."""
    first, second, alphas = case
    mixed = blend(first, second, alphas)
    assert list(mixed) == list(second)
    assert all(mixed[name] is second[name] for name in second if name not in alphas)


@given(state_dicts().filter(lambda case: case[2]), st.floats(0, 1), st.data())
def test_a_coefficient_changes_its_own_tensor_only(case, alpha, data):
    """Changing the coefficient of one tensor leaves every other tensor as it was, bit for bit."""
    first, second, alphas = case
    changed = data.draw(st.sampled_from(list(alphas)))
    before = blend(first, second, alphas)
    after = blend(first, second, {**alphas, changed: alpha})
    assert all(same_bits(before[name], after[name]) for name in second if name != changed)


@given(state_dicts(), NAMES, st.sampled_from([(True, False), (False, True), (False, False)]))
def test_a_coefficient_without_both_tensors_stops(case, name, held):
    """A coefficient whose tensor one of the two checkpoints lacks stops the blend, so no tensor
    is skipped in silence."""
    first, second, alphas = case
    for endpoint, holds in zip((first, second), held):
        endpoint.pop(name, None)
        if holds:
            endpoint[name] = torch.zeros(1)
    with pytest.raises(KeyStop):
        blend(first, second, {**alphas, name: 0.5})


@given(state_dicts(), NAMES, st.lists(SHAPES, min_size=2, max_size=2, unique=True))
def test_endpoints_of_different_shapes_stop(case, name, shapes):
    """Two checkpoints of different architectures stop the blend, also where torch would broadcast
    one shape to the other."""
    first, second, alphas = case
    first[name], second[name] = (torch.zeros(shape) for shape in shapes)
    with pytest.raises(ValueError):
        blend(first, second, {**alphas, name: 0.5})


@given(st.dictionaries(NAMES, FINITE | st.floats(-20, 20)), st.sampled_from([float, torch.tensor]))
def test_coefficients_of_logits_are_bounded_and_ordered(logits, number):
    """Whatever the logits of a fit become, their coefficients stay in [0, 1] and keep the names
    and the ranking of the logits, and a logit of 0 is an even blend."""
    logits = {**logits, "zero": 0.0}
    alphas = sigmoid_alphas({name: number(logit) for name, logit in logits.items()})
    assert list(alphas) == list(logits)
    ranked = [float(alphas[name]) for name in sorted(logits, key=logits.get)]
    assert ranked == sorted(ranked)
    assert 0 <= ranked[0] and ranked[-1] <= 1
    assert float(alphas["zero"]) == 0.5


@given(st.text(alphabet=f"ab0_.{_KEY_SEP}", max_size=12))
def test_stored_coefficient_names_read_back(name):
    """A parameter name read back from a file of coefficients is the name that was written, except
    for a name that holds the separator of that file, which never reads back."""
    stored = encode_name(name)
    assert "." not in stored
    assert (decode_name(stored) == name) == (_KEY_SEP not in name)


@example(FLOAT32.eps)
@example(1 - FLOAT32.eps)
# In float32 this start rounds to 0.
@example(SMALLEST_SUBNORMAL / 4)
@given(st.floats() | st.floats(0, 1))
def test_a_start_is_fittable_or_stops(init_alpha):
    """A start for the fit either stops with a message or gives a coefficient strictly between 0
    and 1, from which a gradient can move it. A start at least ``eps`` away from 0 and from 1 is
    one that float32 tells from both, so it never stops."""
    try:
        logit = _initial_logit(init_alpha)
    except ValueStop:
        assert not FLOAT32.eps <= init_alpha <= 1 - FLOAT32.eps
    else:
        assert 0 < float(torch.sigmoid(torch.tensor(logit))) < 1


@st.composite
def small_networks(draw, *, normalized=False):
    """Draw a network with one hidden layer in double precision, two endpoints for it, a logit per
    parameter tensor, and a batch of inputs with their classes. Each endpoint lists its names in an
    order of its own. ``normalized`` adds a layer with buffers."""
    inputs, hidden, classes = (draw(st.integers(1, 3)) for _ in range(3))
    norm = [nn.BatchNorm1d(hidden)] if normalized else []
    model = nn.Sequential(
        nn.Linear(inputs, hidden), *norm, nn.Tanh(), nn.Linear(hidden, classes)
    ).double()
    parameters = dict(model.named_parameters())

    def endpoint():
        state = {}
        for name in draw(st.permutations(list(model.state_dict()))):
            held = model.state_dict()[name]
            entries = MODERATE if name in parameters else st.integers(0, 2)
            state[name] = draw(tensors(tuple(held.shape), entries, held.numpy().dtype))
        return state

    un, reg = endpoint(), endpoint()
    logits = {name: draw(st.floats(-10, 10)) for name in parameters}
    # Batch normalization needs two samples at least.
    samples = draw(st.integers(2, 4))
    batch = draw(tensors((samples, inputs), MODERATE, np.float64))
    targets = torch.tensor(
        draw(st.lists(st.integers(0, classes - 1), min_size=samples, max_size=samples))
    )
    return model, un, reg, logits, batch, targets


def with_logits(fused, logits):
    """Return ``fused`` in double precision, with its logits set to ``logits``."""
    fused.double()
    with torch.no_grad():
        for name, logit in logits.items():
            fused.beta[encode_name(name)].fill_(logit)
    return fused


@given(small_networks())
def test_gradient_of_every_logit_is_equation_4(case):
    """The fit follows the gradient that Eq. 4 of the paper states: alpha (1 - alpha) times the
    inner product of the gradient of the loss at the blend and the difference of the endpoints."""
    model, un, reg, logits, batch, targets = case
    fused = with_logits(TensorWiseBlend(model, un, reg), logits)
    nn.functional.cross_entropy(fused(batch), targets).backward()

    alphas = {name: 1 / (1 + math.exp(-logit)) for name, logit in logits.items()}
    at_blend = {
        name: (alpha * un[name] + (1 - alpha) * reg[name]).requires_grad_()
        for name, alpha in alphas.items()
    }
    loss = nn.functional.cross_entropy(functional_call(model, at_blend, (batch,)), targets)
    gradients = torch.autograd.grad(loss, list(at_blend.values()))
    for (name, alpha), gradient in zip(alphas.items(), gradients):
        stated = alpha * (1 - alpha) * float((gradient * (un[name] - reg[name])).sum())
        computed = float(fused.beta[encode_name(name)].grad)
        assert abs(computed - stated) < EQUATION_4_TOLERANCE * max(1, abs(stated))


@given(small_networks(normalized=True))
def test_a_fit_returns_a_full_checkpoint_and_leaves_the_endpoints(case):
    """A fit holds one coefficient per parameter tensor, returns a checkpoint with every name of
    the model, blended at the coefficients it holds, and leaves both checkpoints it was given as
    they were."""
    model, un, reg, logits, batch, targets = case
    given_un, given_reg = copy.deepcopy(un), copy.deepcopy(reg)
    fused = with_logits(TensorWiseBlend(model, un, reg), logits)
    assert fused.num_coefficients() == len(logits)

    def check_checkpoint(names):
        checkpoint = fused.materialize()
        assert list(checkpoint) == list(reg)
        assert set(checkpoint) == set(model.state_dict())
        expected = blend(given_un, given_reg, fused.alphas())
        assert all(same_bits(checkpoint[name], expected[name].detach()) for name in names)

    check_checkpoint(reg)
    optimizer = torch.optim.SGD(fused.beta.parameters(), lr=1.0)
    nn.functional.cross_entropy(fused(batch), targets).backward()
    optimizer.step()
    # The forward in training mode updated the running statistics of the blend, its own copies.
    check_checkpoint(logits)
    for endpoint, as_given in ((un, given_un), (reg, given_reg)):
        assert all(same_bits(endpoint[name], as_given[name]) for name in as_given)
