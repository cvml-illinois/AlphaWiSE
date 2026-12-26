"""The tensor-wise blend of any module, on a model of six parameter tensors and one buffer.

One coefficient per parameter tensor, all at 0.5 at the start; the materialized blend is the
mean of the two endpoints with the buffer of the second; the expected count checked only when
given; endpoints of another shape or with an entry the model does not have refused; gradients
reach the coefficients alone, also when the endpoints are handed over as parameters; a forward
in training mode leaves the caller's endpoints as they are; the endpoints move with the module
and stay out of its state dict; a model without a parameter and a model whose state dict
lists one parameter or one buffer under two names refused; the statistics of the coefficients per
branch; and the example of fitting coefficients
for one's own model, run as written, writes a state dict equal to alpha times the first
endpoint plus one minus alpha times the second, per tensor; and the coefficient file read
back, with tied, element-wise and miscounted files refused.

    python tests/library/test_interpolation.py      (or: python -m pytest tests)
"""

import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from alphawise.analysis.coefficients import read_alphas  # noqa: E402
from alphawise.fusion import TensorWiseBlend  # noqa: E402
from alphawise.fusion.blend import coefficient_report  # noqa: E402
from alphawise.utils.checks import ValueStop  # noqa: E402
from support import raises  # noqa: E402

PARAMETERS = [
    "layers.0.weight",
    "layers.0.bias",
    "layers.1.weight",
    "layers.1.bias",
    "layers.2.weight",
    "layers.2.bias",
]


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(4, 3), nn.LayerNorm(3), nn.Linear(3, 2))
        self.register_buffer("shift", torch.zeros(2))

    def forward(self, x):
        return self.layers(x) + self.shift


def endpoints(seed=0):
    """Two random state dicts of Net, buffers included."""
    generator = torch.Generator().manual_seed(seed)
    return [
        {
            name: torch.randn(value.shape, generator=generator)
            for name, value in Net().state_dict().items()
        }
        for _ in range(2)
    ]


def test_blend_of_any_module():
    un, reg = endpoints()
    model = Net()
    original = {name: value.clone() for name, value in model.state_dict().items()}
    fused = TensorWiseBlend(model, un, reg)
    assert fused.num_coefficients() == 6 and set(fused.alphas()) == set(PARAMETERS)
    assert all(float(alpha.detach()) == 0.5 for alpha in fused.alphas().values())
    merged = fused.materialize()
    assert list(merged) == list(reg)
    for name in PARAMETERS:
        assert torch.allclose(merged[name], (un[name] + reg[name]) / 2, atol=1e-7), name
    assert torch.equal(merged["shift"], reg["shift"]), "a buffer passes through from the second"
    assert all(torch.equal(model.state_dict()[k], v) for k, v in original.items()), (
        "the caller's module is untouched"
    )
    # Parameters are read in the caller's storage; the buffer is a copy the blend owns.
    for state, held in ((un, fused.state_dict_un), (reg, fused.state_dict_reg)):
        assert all(held[name].data_ptr() == state[name].data_ptr() for name in PARAMETERS)
        assert held["shift"].data_ptr() != state["shift"].data_ptr()

    TensorWiseBlend(Net(), un, reg, expected_count=6)
    raises(
        ValueStop,
        lambda: TensorWiseBlend(Net(), un, reg, expected_count=499),
        "6 coefficients, expected 499",
        "expected_count=None",
        "fusion.expected_coefficients",
        "null",
    )
    reshaped = {**un, "layers.2.weight": torch.zeros(3, 2)}
    raises(
        ValueError,
        lambda: TensorWiseBlend(Net(), reshaped, reg),
        "layers.2.weight",
        "state_dict_un",
    )
    incomplete = {k: v for k, v in reg.items() if k != "layers.0.bias"}
    missing = raises(
        ValueStop,
        lambda: TensorWiseBlend(Net(), un, incomplete),
        "layers.0.bias",
        "missing from state_dict_reg",
        "plain state dict",
    )
    # The advice on a dtype answers a dtype that differs, not a name that is missing.
    assert "Cast the endpoint" not in missing, missing
    # An entry that is neither a parameter nor a buffer of the model stops in either role.
    for role in ("state_dict_un", "state_dict_reg"):
        states = {"state_dict_un": un, "state_dict_reg": reg}
        states[role] = {**states[role], "extra.weight": torch.zeros(2)}
        raises(
            ValueError,
            lambda: TensorWiseBlend(Net(), **states),
            f"in {role} but neither a parameter nor a buffer of the model",
            "extra.weight",
        )
    raises(ValueError, lambda: TensorWiseBlend(Net(), un, reg, init_alpha=1.0), "init_alpha")

    # One backward of a scalar reaches the coefficients and nothing else.
    fused(torch.randn(5, 4)).sum().backward()
    assert all(p.grad is not None and p.grad.shape == () for p in fused.beta.parameters())
    assert all(p.grad is None and not p.requires_grad for p in fused.base.parameters())
    assert all(p.grad is None for p in model.parameters())
    assert not any(
        t.requires_grad for t in (*fused.state_dict_un.values(), *fused.state_dict_reg.values())
    )
    # Endpoints handed over as parameters, which require a gradient, are frozen all the same.
    live = [
        {name: value.clone().requires_grad_() for name, value in state.items()}
        for state in (un, reg)
    ]
    frozen = TensorWiseBlend(Net(), *live)
    frozen(torch.randn(5, 4)).sum().backward()
    assert not any(
        t.requires_grad for t in (*frozen.state_dict_un.values(), *frozen.state_dict_reg.values())
    )
    assert all(t.grad is None for state in live for t in state.values())


class BatchNormNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(4, 3), nn.BatchNorm1d(3))

    def forward(self, x):
        return self.layers(x)


def test_endpoints_stay_the_callers():
    """Three forwards in training mode update the running statistics of the blend's own copies
    and leave the state dicts the caller passed as they were."""
    generator = torch.Generator().manual_seed(3)
    un, reg = (
        {
            name: torch.randn(value.shape, generator=generator).to(value.dtype).abs()
            for name, value in BatchNormNet().state_dict().items()
        }
        for _ in range(2)
    )
    kept = [{name: value.clone() for name, value in state.items()} for state in (un, reg)]
    fused = TensorWiseBlend(BatchNormNet(), un, reg).train()
    for _ in range(3):
        fused(torch.randn(8, 4, generator=generator))
    for state, original in zip((un, reg), kept):
        assert all(torch.equal(state[name], original[name]) for name in original), (
            "the caller's endpoints are unchanged"
        )
    counter = "layers.1.num_batches_tracked"
    assert int(fused.state_dict_reg[counter]) == int(reg[counter]) + 3
    assert int(fused.materialize()[counter]) == int(reg[counter]) + 3
    assert not torch.equal(
        fused.state_dict_reg["layers.1.running_mean"], reg["layers.1.running_mean"]
    )


def test_endpoints_hold_the_whole_state_dict():
    """A buffer of the state dict that an endpoint lacks stops in either role, and so does an
    endpoint of another dtype than the model."""
    generator = torch.Generator().manual_seed(5)
    un, reg = (
        {
            name: torch.randn(value.shape, generator=generator).to(value.dtype).abs()
            for name, value in BatchNormNet().state_dict().items()
        }
        for _ in range(2)
    )
    TensorWiseBlend(BatchNormNet(), un, reg)
    for role in ("state_dict_un", "state_dict_reg"):
        states = {"state_dict_un": un, "state_dict_reg": reg}
        states[role] = {
            name: value for name, value in states[role].items() if "running" not in name
        }
        raises(
            ValueError,
            lambda: TensorWiseBlend(BatchNormNet(), **states),
            f"missing from {role}: ['layers.1.running_mean', 'layers.1.running_var']",
        )
        # The batch counter, a tensor of no dimension, is required like the running statistics.
        counter = "layers.1.num_batches_tracked"
        states = {"state_dict_un": un, "state_dict_reg": reg}
        assert states[role][counter].dim() == 0
        states[role] = {name: value for name, value in states[role].items() if name != counter}
        raises(
            ValueError,
            lambda: TensorWiseBlend(BatchNormNet(), **states),
            f"missing from {role}: ['{counter}']",
        )
        states = {"state_dict_un": un, "state_dict_reg": reg}
        states[role] = {
            name: value.half() if value.is_floating_point() else value
            for name, value in states[role].items()
        }
        retyped = raises(
            ValueStop,
            lambda: TensorWiseBlend(BatchNormNet(), **states),
            f"dtype differs from the model's in {role}: ['layers.0.weight', 'layers.0.bias'",
            "torch.float16 where the model holds torch.float32",
            "Cast the endpoint or the model",
        )
        # The hint on how to unwrap an endpoint answers names that differ, not a dtype or a shape.
        assert "plain state dict" not in retyped, retyped
        # The dtype it names is the one of the first retyped tensor.
        states = {"state_dict_un": un, "state_dict_reg": reg}
        states[role] = {
            **states[role],
            "layers.0.weight": states[role]["layers.0.weight"].half(),
            "layers.0.bias": states[role]["layers.0.bias"].double(),
        }
        raises(
            ValueStop,
            lambda: TensorWiseBlend(BatchNormNet(), **states),
            f"dtype differs from the model's in {role}: ['layers.0.weight', 'layers.0.bias'] "
            "(torch.float16 where the model holds torch.float32)",
        )
        # A buffer of another shape is another architecture, as a parameter of another shape is.
        states = {"state_dict_un": un, "state_dict_reg": reg}
        states[role] = {**states[role], "layers.1.running_var": torch.ones(5)}
        reshaped = raises(
            ValueStop,
            lambda: TensorWiseBlend(BatchNormNet(), **states),
            f"shape differs from the model's in {role}: ['layers.1.running_var']",
        )
        assert "plain state dict" not in reshaped, reshaped


def test_start_of_the_coefficients():
    """The start has to lie in (0, 1) as the float32 coefficient the blend holds: a value
    that rounds to 0 or to 1 there would leave every logit without a gradient."""
    un, reg = endpoints()
    for outside in (0.0, 1.0, -0.2, 1.5):
        raises(
            ValueStop,
            lambda: TensorWiseBlend(Net(), un, reg, init_alpha=outside),
            f"init_alpha must lie in (0, 1), got {outside}",
        )
    for rounded, end in ((0.999999999999, 1), (1e-46, 0)):
        raises(
            ValueStop,
            lambda: TensorWiseBlend(Net(), un, reg, init_alpha=rounded),
            f"init_alpha is {rounded!r}",
            f"float32 coefficient {end}:",
            "gradient of every logit is zero",
            f"farther from {end}",
        )
    for inside in (1e-12, 0.01, 0.99, 0.999999):
        fused = TensorWiseBlend(Net(), un, reg, init_alpha=inside)
        alpha = float(next(iter(fused.alphas().values())).detach())
        assert 0.0 < alpha < 1.0 and math.isclose(alpha, inside, rel_tol=1e-4), (inside, alpha)
        fused(torch.randn(5, 4)).sum().backward()
        assert any(float(p.grad) != 0.0 for p in fused.beta.parameters()), inside


def test_endpoint_parameters_are_read_in_place():
    """What the class documents: the parameters of an endpoint are read in place and not
    copied, so a caller who changes them changes the blend; every other entry is a copy."""
    assert "read in place and not copied" in " ".join(TensorWiseBlend.__doc__.split())
    live = BatchNormNet()
    reg = live.state_dict()
    un = {name: value.clone() for name, value in reg.items()}
    fused = TensorWiseBlend(BatchNormNet(), un, reg)
    before = fused.materialize()
    with torch.no_grad():
        for tensor in live.state_dict().values():
            tensor.add_(1)
    after = fused.materialize()
    assert torch.allclose(after["layers.0.weight"], before["layers.0.weight"] + 0.5)
    assert torch.equal(after["layers.1.running_mean"], before["layers.1.running_mean"])


def test_blend_moves_with_the_module():
    """A cast, which moves a module the way .to() and .cuda() do, takes the endpoints along;
    they are not part of the module's state dict."""
    un, reg = endpoints()
    fused = TensorWiseBlend(Net(), un, reg)
    keys = set(fused.state_dict())
    assert keys == (
        {f"base.{name}" for name in Net().state_dict()}
        | {f"beta.{name.replace('.', '#')}" for name in PARAMETERS}
    ), keys
    assert fused.device == torch.device("cpu")
    assert fused.double() is fused and set(fused.state_dict()) == keys
    assert all(t.dtype == torch.float64 for t in fused.state_dict().values()), (
        "the logits and the frozen copy of the model are cast"
    )
    for state in (fused.state_dict_un, fused.state_dict_reg):
        assert list(state) == list(reg) and all(t.dtype == torch.float64 for t in state.values())
    assert all(t.dtype == torch.float32 for state in (un, reg) for t in state.values())
    out = fused(torch.randn(5, 4, dtype=torch.float64))
    assert out.dtype == torch.float64
    merged = fused.materialize()
    for name in PARAMETERS:
        assert torch.equal(merged[name], (un[name].double() + reg[name].double()) / 2), name
    # A move to another device: the meta device holds no data, so it exists on every machine. A
    # blend that is built on a device holds every tensor there as well.
    for there in (fused.to("meta"), TensorWiseBlend(Net(), un, reg, device="meta")):
        assert there.device.type == "meta"
        assert all(
            t.device.type == "meta"
            for state in (there.state_dict(), there.state_dict_un, there.state_dict_reg)
            for t in state.values()
        )
    # The arguments of Module._apply, positional or by keyword, reach its own traversal: with
    # recurse=False the coefficients stay and the endpoints still follow the call.
    for move in (
        lambda blend: blend._apply(lambda t: t.to("meta"), False),
        lambda blend: blend.to_empty(device="meta", recurse=False),
    ):
        kept = TensorWiseBlend(Net(), un, reg)
        move(kept)
        assert kept.device.type == "cpu"
        assert all(
            t.device.type == "meta"
            for state in (kept.state_dict_un, kept.state_dict_reg)
            for t in state.values()
        )


class Tied(nn.Module):
    """Two layers that share one weight tensor."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(3, 3, bias=False)
        self.decoder = nn.Linear(3, 3, bias=False)
        self.decoder.weight = self.encoder.weight


class SharedBuffer(nn.Module):
    """Two layers that register one buffer, each under its own name, in the state dict or
    outside it."""

    def __init__(self, persistent: bool = True):
        super().__init__()
        self.first, self.second = nn.Linear(3, 3), nn.Linear(3, 3)
        window = torch.ones(3)
        self.first.register_buffer("window", window, persistent=persistent)
        self.second.register_buffer("window", window, persistent=persistent)

    def forward(self, x):
        return self.second(self.first(x) * self.first.window) * self.second.window


def test_models_the_blend_refuses():
    raises(
        ValueError, lambda: TensorWiseBlend(nn.ReLU(), {}, {}), "the model has no parameter tensor"
    )
    state = Tied().state_dict()
    assert list(state) == ["encoder.weight", "decoder.weight"]
    raises(
        ValueError,
        lambda: TensorWiseBlend(Tied(), state, state),
        "registers a parameter tensor under more than one name",
        "decoder.weight",
    )
    state = SharedBuffer().state_dict()
    assert {"first.window", "second.window"} < set(state)
    raises(
        ValueError,
        lambda: TensorWiseBlend(SharedBuffer(), state, state),
        "registers a buffer under more than one name",
        "second.window",
        "one tensor per buffer name",
    )
    # Kept out of the state dict, a shared buffer is never handed to the forward: it blends.
    state = SharedBuffer(persistent=False).state_dict()
    assert not {"first.window", "second.window"} & set(state)
    fused = TensorWiseBlend(SharedBuffer(persistent=False), state, state)
    assert fused(torch.ones(2, 3)).shape == (2, 3)


def test_coefficient_report():
    """Count, mean, population standard deviation, minimum and maximum per branch and over
    all coefficients; a branch without a coefficient reports zeros, and a branch outside the
    list is reported after the listed ones when it holds a coefficient."""
    alphas = {"a.weight": 0.1, "a.bias": 0.4, "b.weight": 0.9}
    report = coefficient_report(alphas, lambda name: name[0], ("a", "b", "c"))
    expected = {
        "a": (2, 0.25, 0.15, 0.1, 0.4),
        "b": (1, 0.9, 0.0, 0.9, 0.9),
        "c": (0, 0.0, 0.0, 0.0, 0.0),
        "all": (3, 1.4 / 3, math.sqrt(0.98 / 3 - (1.4 / 3) ** 2), 0.1, 0.9),
    }
    assert list(report) == list(expected)
    for branch, (count, *statistics) in expected.items():
        assert report[branch]["count"] == count, branch
        for name, value in zip(("mean", "std", "min", "max"), statistics):
            assert math.isclose(report[branch][name], value, abs_tol=1e-6), (branch, name)
    beyond = coefficient_report(alphas, lambda name: name[0], ("a", "c"))
    assert list(beyond) == ["a", "c", "b", "all"]
    assert (
        beyond["b"] == report["b"] and beyond["a"] == report["a"] and beyond["all"] == report["all"]
    )


def test_fitting_your_own_model():
    """The example of fitting coefficients for any model, with a toy memory and loss."""
    with tempfile.TemporaryDirectory() as scratch:
        un, reg = endpoints(seed=1)
        torch.save(un, Path(scratch) / "finetuned.pt")
        torch.save(reg, Path(scratch) / "regularized.pt")
        generator = torch.Generator().manual_seed(2)
        memory_loader = [
            (torch.randn(8, 4, generator=generator), torch.randint(0, 2, (8,), generator=generator))
            for _ in range(5)
        ]

        fused = TensorWiseBlend(
            Net(),
            torch.load(Path(scratch) / "finetuned.pt"),
            torch.load(Path(scratch) / "regularized.pt"),
        )
        optimizer = torch.optim.Adam(fused.beta.parameters(), lr=1e-1)
        for images, labels in memory_loader:
            loss = F.cross_entropy(fused(images), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        torch.save(fused.materialize(), Path(scratch) / "fused.pt")

        written = torch.load(Path(scratch) / "fused.pt")
        alphas = fused.alphas()
        assert all(float(alpha.detach()) != 0.5 for alpha in alphas.values()), (
            "the fit moved every alpha"
        )
        for name in PARAMETERS:
            alpha = alphas[name].detach()
            assert torch.equal(written[name], alpha * un[name] + (1.0 - alpha) * reg[name]), name
        assert torch.equal(written["shift"], reg["shift"])


def test_coefficient_file_round_trip():
    """The coefficient file in the format the fit writes, read back; tied, element-wise and
    miscounted files refused."""
    un, reg = endpoints()
    fused = TensorWiseBlend(Net(), un, reg)
    with torch.no_grad():
        for index, logit in enumerate(fused.beta.values()):
            logit.fill_(0.3 * index - 0.7)
    stored = {
        "beta": fused.beta.state_dict(),
        "alphas": {k: float(v.detach()) for k, v in fused.alphas().items()},
        "endpoints": {"plastic": "un", "stable": "reg"},
    }
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "learned_alphas.pth"
        torch.save(stored, path)
        alphas = read_alphas(path)
        assert alphas == read_alphas(path, expected_count=6)
        assert set(alphas) == {name.replace(".", "#") for name in PARAMETERS}
        for key, logit in fused.beta.items():
            expected = 1.0 / (1.0 + math.exp(-float(logit.detach())))
            assert math.isclose(alphas[key], expected, rel_tol=1e-12), key
        raises(
            ValueStop,
            lambda: read_alphas(path, expected_count=499),
            str(path),
            "6 coefficients, expected 499, one per parameter tensor",
            "the file is the fit of another model",
            "Read the coefficient file of a fit of this model",
        )
        tied = {**stored, "granularity": "layer", "beta": {"layers": torch.tensor(0.0)}}
        # One logit per tensor, so only the granularity the file states tells it is tied.
        tagged = {**stored, "granularity": "layer"}
        untagged = {**stored, "beta": {"layers": torch.tensor(0.0)}}
        element = {**stored, "beta": {k: torch.zeros(2) for k in stored["beta"]}}
        for name, document in (
            ("tied", tied),
            ("tagged", tagged),
            ("untagged tied", untagged),
            ("element", element),
        ):
            torch.save(document, path)
            raises(ValueError, lambda: read_alphas(path), "not a tensor-wise fit")


if __name__ == "__main__":
    test_blend_of_any_module()
    test_endpoints_stay_the_callers()
    test_endpoints_hold_the_whole_state_dict()
    test_start_of_the_coefficients()
    test_endpoint_parameters_are_read_in_place()
    test_blend_moves_with_the_module()
    test_models_the_blend_refuses()
    test_coefficient_report()
    test_fitting_your_own_model()
    test_coefficient_file_round_trip()
    print(
        "interpolation OK: one coefficient per tensor of any module, the mean at 0.5 with the "
        "buffer of the second endpoint, the count checked only when given, mismatched "
        "endpoints and entries the model does not have refused, gradients on the coefficients "
        "only, the caller's endpoints unchanged by a forward in training mode, the endpoints "
        "moved with the module and outside its state dict, a model without a parameter or with "
        "one parameter or buffer under two names refused, the statistics of the coefficients "
        "per branch, the example fit writes "
        "alpha * first + (1 - alpha) * second per tensor, the coefficient file read back and "
        "tied, element-wise and miscounted files refused"
    )
