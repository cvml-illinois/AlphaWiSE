"""The blend at a coefficient other than one half, what it refuses, the AudioCLIP wrapper, the
objectives of the fit, the fitter's steps, and what the fit's driver hands to the blend, the
loader and the fitter, each with the expensive part replaced.

    python tests/library/test_fusion.py      (or: python -m pytest tests)
"""

import contextlib
import io
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import alphawise.fusion.core as core  # noqa: E402
import alphawise.fusion.fit as fit  # noqa: E402
import alphawise.fusion.wiseft as wiseft  # noqa: E402
from alphawise.config import load  # noqa: E402
from alphawise.fusion import TensorWiseBlend, blend  # noqa: E402
from alphawise.utils.checks import KeyStop  # noqa: E402
from support import (  # noqa: E402
    FIT_CONFIG,
    FitterSpy,
    LoaderSpy,
    Recorder,
    build_toy,
    corpus,
    corpus_overrides,
    fuse,
    patched,
    raises,
    repository_stand_in,
    toy_checkpoints,
)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(3, 2)
        self.register_buffer("ids", torch.arange(2))

    def forward(self, x, scale=1.0):
        return self.fc(x) * scale


def states(seed):
    generator = torch.Generator().manual_seed(seed)
    return {
        "fc.weight": torch.randn(2, 3, generator=generator),
        "fc.bias": torch.randn(2, generator=generator),
        "ids": torch.arange(2),
    }


def test_blend_at_a_coefficient_other_than_one_half():
    un, reg = states(1), states(2)
    model = Net()
    fused = TensorWiseBlend(model, un, reg, init_alpha=0.3)
    assert all(abs(alpha.item() - 0.3) < 1e-6 for alpha in fused.alphas().values())
    merged = fused.materialize()
    for name in ("fc.weight", "fc.bias"):
        assert torch.allclose(merged[name], 0.3 * un[name] + 0.7 * reg[name], atol=1e-6), name
    x = torch.randn(4, 3)
    assert torch.allclose(fused(x, scale=3.0), 3.0 * fused(x)), "keyword arguments reach the model"
    assert all(p.requires_grad for p in model.parameters()) and fused.base is not model, (
        "the caller's module stays trainable and the blend runs through a copy"
    )
    merged["ids"].add_(5)
    assert torch.equal(fused.materialize()["ids"], torch.arange(2)), (
        "the dict of materialize() is the caller's to change"
    )

    live = {
        name: value.clone().requires_grad_(value.is_floating_point()) for name, value in un.items()
    }
    fused = TensorWiseBlend(Net(), live, reg)
    fused(x).sum().backward()
    assert all(value.grad is None for value in live.values()), "no gradient reaches an endpoint"

    raises(ValueError, lambda: TensorWiseBlend(Net(), un, reg, init_alpha=0.0), "init_alpha")
    raises(
        ValueError,
        lambda: TensorWiseBlend(Net(), un, reg, expected_count=1),
        "2 coefficients, expected 1",
    )


def test_blend_refuses_what_does_not_correspond():
    raises(
        ValueError,
        lambda: blend({"w": torch.ones(3, 1)}, {"w": torch.ones(1, 3)}, {"w": 0.5}),
        "'w' differs in shape",
        "(3, 1) vs (1, 3)",
    )
    raises(
        KeyStop,
        lambda: blend({"w": torch.ones(2)}, {"v": torch.ones(2)}, {"w": 0.5}),
        "absent from a state dict",
        "Rename such a parameter",
    )


def test_audioclip_wrapper_keeps_roles_count_and_coefficient():
    with tempfile.TemporaryDirectory() as scratch, patched(core, build_audioclip=build_toy):
        un_path, reg_path = toy_checkpoints(scratch)
        un, reg = torch.load(un_path), torch.load(reg_path)
        model = core.TensorWiseInterpolation(
            un_path, reg_path, init_alpha=0.3, expected_count=4, device="cpu"
        )
        merged = model.materialize()
        for name in ("visual.weight", "audio.weight", "token_embedding.weight", "logit_scale"):
            assert torch.allclose(merged[name], 0.3 * un[name] + 0.7 * reg[name], atol=1e-6), name
        assert torch.equal(merged["window"], reg["window"])
        raises(
            ValueError,
            lambda: core.TensorWiseInterpolation(
                un_path, reg_path, expected_count=499, device="cpu"
            ),
            "4 coefficients, expected 499",
        )

        report = model.alpha_report()
        assert {
            branch: report[branch]["count"] for branch in ("image", "text", "audio", "temperature")
        } == {"image": 1, "text": 1, "audio": 1, "temperature": 1}
        with torch.no_grad():
            model.beta["audio#weight"].fill_(2.0)
        expected_mean = (3 * 0.3 + float(torch.sigmoid(torch.tensor(2.0)))) / 4
        assert abs(model.alpha_report()["all"]["mean"] - expected_mean) < 1e-6

        (audio, image, text, indices), _ = model(
            torch.ones(1, 2), torch.zeros(1, 2), ["t"], torch.arange(1)
        )
        assert (
            float(audio.sum()) == 2
            and float(image.sum()) == 0
            and text == ["t"]
            and indices.tolist() == [0]
        ), "the four arguments reach the backbone in their order"

        blended = wiseft.fixed_blend(un_path, reg_path, alpha=0.3, device="cpu")
        assert torch.allclose(
            blended["visual.weight"],
            0.3 * un["visual.weight"] + 0.7 * reg["visual.weight"],
            atol=1e-6,
        )


def test_objectives_name_their_modalities():
    assert fit.modality_mask("joint") == (True, True, True)
    assert fit.modality_mask("a2t") == (True, False, True)
    assert fit.modality_mask("i2a") == (True, True, False)
    assert fit.modality_mask("i2t") == (False, True, True)
    raises(ValueError, lambda: fit.modality_mask("t2a"), "directions must be one of")
    loss = torch.tensor(6.0)
    assert float(fit.rescale_loss(loss, "joint", "legacy_audioclip")) == 6.0
    assert float(fit.rescale_loss(loss, "joint", "paper_eq3")) == 6.0, "3! / (2 * 3)"
    assert float(fit.rescale_loss(loss, "a2t", "paper_eq3")) == 3.0, "1! / (2 * 1)"
    raises(ValueError, lambda: fit.rescale_loss(loss, "a2t", "other"), "unknown loss_normalization")


def batch(size=2):
    return [
        [torch.zeros(3) for _ in range(size)],
        [torch.zeros(3) for _ in range(size)],
        [["label"] for _ in range(size)],
    ]


def test_fitter_steps_adam_on_the_objective():
    with contextlib.redirect_stdout(io.StringIO()):
        for directions, seen in (
            ("joint", (True, True, True)),
            ("a2t", (True, False, True)),
            ("i2a", (True, True, False)),
            ("i2t", (False, True, True)),
        ):
            model = Recorder()
            fitter = fit.CoefficientFitter(model, directions=directions, lr=0.1)
            assert isinstance(fitter.optimizer, torch.optim.Adam)
            assert fitter.optimizer.defaults["lr"] == 0.1
            first = fitter.step(batch())
            assert model.calls == [(*seen, 2)], directions
            # Adam's first step moves a logit by lr against the sign of its gradient.
            assert first == 1.0 and abs(model.beta["w"].item() - 0.1) < 1e-6
            fitter.step(batch())
            # With the gradient cleared between the steps, the second one is 0.0996 long.
            assert abs(model.beta["w"].item() - 0.2) < 1e-3, model.beta["w"].item()
        raises(
            ValueError,
            lambda: fit.CoefficientFitter(Recorder(), audio_ttf_term="off"),
            "audio_ttf_term",
        )
        history = fit.CoefficientFitter(Recorder(), lr=0.1).run([batch(), batch()], epochs=3)
    assert len(history) == 3 and history[0] > history[-1]


def image_ids(triples):
    return {Path(image).name[:11] for image, _, _ in triples}


def run_fit_phase(scratch, name, **overrides):
    """fit_phase on the six-clip corpus with the blend, the loader and the fitter replaced."""
    roots = corpus(Path(scratch) / name)
    cfg = load(
        "fusion/normal_ewc.yaml",
        env={},
        cli_overrides={
            **corpus_overrides(roots),
            "data.train_clips": None,
            "continual.classes_per_phase": 2,
            "fusion.data.memory_size": 2,
            "fusion.fit.batch_size": 4,
            "fusion.fit.epochs": 3,
            "fusion.fit.directions": "a2t",
            "fusion.fit.optimizer.lr": 0.02,
            "train.dataloader.num_workers": 0,
            **overrides,
        },
    )
    seeds = []
    LoaderSpy.made.clear()
    FitterSpy.made.clear()
    out_dir = Path(scratch) / name / "out"
    with (
        patched(
            fit,
            TensorWiseInterpolation=Recorder,
            DataLoader=LoaderSpy,
            CoefficientFitter=FitterSpy,
            seed_everything=lambda seed: seeds.append(seed) or seed,
        ),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        fit.fit_phase(cfg, 1, out_dir)
    stored = torch.load(out_dir / "learned_alphas.pth")
    return cfg, seeds, stored


def test_fit_driver_hands_on_its_settings():
    with tempfile.TemporaryDirectory() as scratch:
        cfg, seeds, stored = run_fit_phase(scratch, "forward")
        loader, fitter = LoaderSpy.made[0], FitterSpy.made[0]
        dataset = loader.dataset
        assert seeds == [42] and loader.kwargs["worker_init_fn"] is not None, "the fit is seeded"
        assert fitter.model.kwargs["init_alpha"] == 0.5
        # The class-balanced memory of phase 0 and one clip per class of phase 1.
        assert image_ids(dataset.exemplars) == {"Y0123456789", "_bc-defgh_j"}, image_ids(
            dataset.exemplars
        )
        assert image_ids(dataset.current_phase) == {"abcdefghij_", "-bcdefghijk"}
        # A fitting set of exactly one batch is fitted.
        assert len(dataset) == 4 == loader.kwargs["batch_size"]
        assert loader.kwargs["shuffle"] is True and loader.kwargs["drop_last"] is True
        assert fitter.kwargs["directions"] == "a2t" and fitter.kwargs["lr"] == 0.02
        assert fitter.kwargs["loss_normalization"] == "legacy_audioclip"
        assert fitter.ran == (loader, 3)
        assert set(stored) >= {
            "beta",
            "alphas",
            "report",
            "endpoints",
            "class_order",
            "objective",
            "memory_size",
        }
        assert list(stored["beta"]) == ["w"] and stored["alphas"] == {"w": 0.5}
        assert stored["endpoints"] == {"plastic": "normal", "stable": "ewc"}
        assert (stored["class_order"], stored["objective"], stored["memory_size"]) == (
            "forward",
            "a2t",
            2,
        )

        # The reverse class order fits on the reverse partition: phase 1 holds the first classes.
        run_fit_phase(
            scratch, "reverse", **{"continual.class_order": "reverse", "fusion.fit.batch_size": 2}
        )
        assert image_ids(LoaderSpy.made[0].dataset.current_phase) <= {
            "Yabcdefghij",
            "klmnopqrstu",
            "_bc-defgh_j",
            "Y0123456789",
        }

        # A fixed coefficient reaches the blend and fits nothing.
        _, seeds, stored = run_fit_phase(
            scratch, "fixed", **{"fusion.alpha": 0.3, "fusion.fit.epochs": 0}
        )
        assert not LoaderSpy.made and not FitterSpy.made and seeds == []
        assert stored["objective"] is None and stored["memory_size"] is None

        with patched(fit, TensorWiseInterpolation=Recorder):
            fixed = load("fusion/normal_ewc.yaml", env={}, cli_overrides={"fusion.alpha": 0.3})
            raises(
                ValueError, lambda: fit.fit_phase(fixed, 1, Path(scratch) / "x"), "nothing to fit"
            )
            unfitted = load(
                "fusion/normal_ewc.yaml", env={}, cli_overrides={"fusion.fit.epochs": 0}
            )
            raises(
                ValueError,
                lambda: fit.fit_phase(unfitted, 1, Path(scratch) / "x"),
                "zero-epoch fit",
            )
            with patched(fit.dist, is_distributed=lambda: True):
                raises(
                    RuntimeError,
                    lambda: fit.fit_phase(fixed, 1, Path(scratch) / "x"),
                    "single process",
                )


def test_fixed_coefficient_reaches_the_blend():
    built = []

    class Blend(Recorder):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            built.append(kwargs)

    with (
        tempfile.TemporaryDirectory() as scratch,
        patched(fit, TensorWiseInterpolation=Blend),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        cfg = load("fusion/wiseft_half.yaml", env={}, cli_overrides={"fusion.alpha": 0.3})
        fit.fit_phase(cfg, 1, Path(scratch) / "out")
    assert built[0]["init_alpha"] == 0.3 and built[0]["expected_count"] == 499


def test_fit_takes_its_phases_from_the_config_or_the_flag():
    with repository_stand_in():
        assert sorted(fuse("--config", str(FIT_CONFIG), "--out-dir", "by_config")) == [
            1,
            2,
            3,
            4,
            5,
            6,
            7,
        ]
        assert sorted(
            fuse("--config", str(FIT_CONFIG), "--out-dir", "by_flag", "--phases", "2,5")
        ) == [2, 5]


if __name__ == "__main__":
    test_blend_at_a_coefficient_other_than_one_half()
    test_blend_refuses_what_does_not_correspond()
    test_audioclip_wrapper_keeps_roles_count_and_coefficient()
    test_objectives_name_their_modalities()
    test_fitter_steps_adam_on_the_objective()
    test_fit_driver_hands_on_its_settings()
    test_fixed_coefficient_reaches_the_blend()
    test_fit_takes_its_phases_from_the_config_or_the_flag()
    print(
        "fusion OK: the blend at a coefficient of its own with the buffer of the second endpoint, "
        "what it refuses, the roles and the count through the AudioCLIP wrapper, the modalities "
        "of each objective, Adam on the logits, and the settings the fit hands on"
    )
