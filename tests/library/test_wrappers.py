"""The two backbone wrappers of the blend, with each backbone replaced by a small model.

python -m alphawise.fusion.fit on the AudioCLIP wrapper: the expected count of the config
reaches the blend and stops a backbone of another size, alpha weights the un endpoint and
1 - alpha the reg endpoint in the file the fit writes, the buffer comes from the reg endpoint,
an endpoint path set on the command line is read, and the report covers a backbone that has no
tensor in one branch. The fixed blend of the CLIP wrapper: the same roles and buffer.

    python tests/library/test_wrappers.py      (or: python -m pytest tests)
"""

import contextlib
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import alphawise.continual_clip.interpolate as clip_interpolate  # noqa: E402
import alphawise.fusion.core as core  # noqa: E402
import alphawise.fusion.fit as fit  # noqa: E402
from alphawise.config import load  # noqa: E402
from alphawise.continual_clip.optimize_alpha import fixed_blend  # noqa: E402
from alphawise.fusion.blend import coefficient_report  # noqa: E402
from alphawise.models.factory import COEFFICIENTS_PER_BRANCH, branch_of  # noqa: E402
from alphawise.utils.checks import ValueStop  # noqa: E402
from support import SCRIPTS, load_module, patched, raises, repository_stand_in  # noqa: E402

ALPHA = 0.3


class Backbone(nn.Module):
    """A parameter tensor in the image, text and temperature branches, in the audio branch
    too unless told otherwise, and one buffer."""

    def __init__(self, audio: bool = True):
        super().__init__()
        self.visual = nn.Linear(2, 2)
        self.token_embedding = nn.Embedding(3, 2)
        self.logit_scale = nn.Parameter(torch.zeros(()))
        if audio:
            self.audio = nn.Linear(2, 2, bias=False)
        self.register_buffer("window", torch.zeros(2))


def builder(**kwargs):
    """A stand-in for build_audioclip and build_clip: the small model, loaded from a file."""

    def build(checkpoint=None):
        model = Backbone(**kwargs)
        if checkpoint is not None:
            model.load_state_dict(torch.load(checkpoint))
        return model

    return build


def random_state(seed: int, **kwargs) -> dict:
    generator = torch.Generator().manual_seed(seed)
    return {
        name: torch.randn(value.shape, generator=generator)
        for name, value in Backbone(**kwargs).state_dict().items()
    }


def assert_roles(written, coefficients, un, reg, parameters):
    """The written state dict is alpha * un + (1 - alpha) * reg per tensor, alpha read from
    the logits of the coefficient file, whose alphas are the same numbers, and its buffer is
    the reg endpoint's."""
    assert set(coefficients["alphas"]) == set(parameters)
    for name in parameters:
        alpha = torch.sigmoid(coefficients["beta"][name.replace(".", "#")])
        assert abs(float(alpha) - ALPHA) < 1e-6, (name, float(alpha))
        assert coefficients["alphas"][name] == float(alpha), name
        assert torch.equal(written[name], alpha * un[name] + (1.0 - alpha) * reg[name]), name
    assert torch.equal(written["window"], reg["window"])
    assert not torch.equal(un["window"], reg["window"])


def fit_fixed(scratch: Path, name: str, *extra, **kwargs):
    """Run the fit's main at a fixed coefficient on two saved endpoints of the small model, the
    un endpoint named by a path template on the command line and the reg endpoint by its run
    directory. Returns the two endpoints and the folder of phase 1."""
    un, reg = random_state(1, **kwargs), random_state(2, **kwargs)
    (scratch / name / "reg" / "phase_1").mkdir(parents=True)
    torch.save(un, scratch / name / "un_task1.pt")
    torch.save(reg, scratch / name / "reg" / "phase_1" / "model_weights_epoch_30.pth")
    build = builder(**kwargs)
    with patched(core, build_audioclip=build), contextlib.redirect_stdout(io.StringIO()):
        fit.main(
            [
                "--config",
                "fusion/normal_ewc.yaml",
                "--out-dir",
                f"{name}/fused",
                "--phases",
                "1",
                "--set",
                f"fusion.alpha={ALPHA}",
                "--set",
                "fusion.fit.epochs=0",
                "--set",
                f"fusion.source.un.path={scratch}/{name}/un_task{{phase}}.pt",
                "--set",
                f"fusion.source.reg.root={scratch}/{name}/reg",
                *extra,
            ]
        )
    return un, reg, scratch / name / "fused" / "phase_1"


def test_fit_through_the_audioclip_wrapper():
    with repository_stand_in() as scratch:
        raises(
            ValueError,
            lambda: fit_fixed(scratch, "counted"),
            "5 coefficients, expected 499",
            "fusion.expected_coefficients",
        )
        any_count = ("--set", "fusion.expected_coefficients=null")
        un, reg, out = fit_fixed(scratch, "fused", *any_count)
        coefficients = torch.load(out / "learned_alphas.pth", map_location="cpu")
        parameters = [name for name, _ in Backbone().named_parameters()]
        written = torch.load(out / "learnable_wiseft_model.pth", map_location="cpu")
        assert_roles(written, coefficients, un, reg, parameters)
        counts = {branch: stats["count"] for branch, stats in coefficients["report"].items()}
        assert counts == {"image": 2, "text": 1, "audio": 1, "temperature": 1, "all": 5}, counts

        # A backbone with no tensor in the audio branch: the report gives that branch zeros.
        _, _, out = fit_fixed(scratch, "no_audio", *any_count, audio=False)
        report = torch.load(out / "learned_alphas.pth", map_location="cpu")["report"]
        assert report["audio"] == {"count": 0, "mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
        assert report["all"]["count"] == 4 and abs(report["all"]["mean"] - ALPHA) < 1e-6, report


def test_fit_of_two_equal_endpoints_stops():
    """Two endpoints that hold the same values in every parameter tensor stop a fit where it
    starts, in the fit and in the two scripts that repeat its protocol; a fixed blend of
    them is written, since blending a model with itself is allowed."""
    with repository_stand_in() as scratch:
        state = random_state(1)
        for file in ("un_task1.pt", "reg_task1.pt", "other_buffer_task1.pt", "other_task1.pt"):
            torch.save(state, scratch / file)
        torch.save({**state, "window": state["window"] + 1}, scratch / "other_buffer_task1.pt")
        torch.save({**state, "audio.weight": state["audio.weight"] + 1}, scratch / "other_task1.pt")

        def settings(reg, *extra):
            return [
                "--set",
                f"fusion.source.un.path={scratch}/un_task{{phase}}.pt",
                "--set",
                f"fusion.source.reg.path={scratch}/{reg}_task{{phase}}.pt",
                "--set",
                "fusion.expected_coefficients=null",
                *extra,
            ]

        def fit_main(reg, *extra):
            with (
                patched(core, build_audioclip=builder()),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                fit.main(
                    [
                        "--config",
                        "fusion/normal_ewc.yaml",
                        "--out-dir",
                        f"fits/{reg}",
                        "--phases",
                        "1",
                        *settings(reg, *extra),
                    ]
                )

        equal = (
            "the two endpoints hold the same values in every parameter tensor",
            f"{scratch}/un_task1.pt",
            "fusion.source.un and fusion.source.reg",
        )
        raises(ValueStop, lambda: fit_main("reg"), *equal, f"{scratch}/reg_task1.pt")
        # A buffer is no parameter: the endpoints are still one model to the coefficients.
        raises(ValueError, lambda: fit_main("other_buffer"), *equal)
        assert not Path("fits/reg/phase_1/learnable_wiseft_model.pth").exists()
        fit_main("reg", "--set", "fusion.alpha=0.5", "--set", "fusion.fit.epochs=0")
        assert Path("fits/reg/phase_1/learnable_wiseft_model.pth").is_file()
        # Two endpoints that differ in one tensor pass, and the fit goes on to its data.
        raises(FileNotFoundError, lambda: fit_main("other"), "data")

        cfg = load(
            "fusion/normal_ewc.yaml",
            env={},
            cli_overrides={
                key: value
                for key, value in (setting.split("=", 1) for setting in settings("reg")[1::2])
            }
            | {"fusion.expected_coefficients": None},
        )
        for name, arguments in (("granularity", ("tensor",)), ("matched_updates", (840,))):
            script = load_module(SCRIPTS / f"{name}.py")
            with (
                patched(core, build_audioclip=builder()),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                raises(
                    ValueError,
                    lambda: script.fit_phase(cfg, 1, *arguments, Path(f"fits/{name}")),
                    *equal,
                )


def test_branch_of_a_tensor_name():
    """The branch of a name of the backbone, and ``other`` for a name of none of its encoders,
    which the report then counts in a branch of its own and in no listed one."""
    names = {
        "visual.conv1.weight": "image",
        "visual.positional_embedding": "image",
        "audio.layer1.0.conv1.weight": "audio",
        "logit_scale": "temperature",
        "logit_scale_at": "temperature",
        "token_embedding.weight": "text",
        "positional_embedding": "text",
        "transformer.resblocks.0.ln_1.weight": "text",
        "ln_final.bias": "text",
        "text_projection": "text",
    }
    assert {name: branch_of(name) for name in names} == names
    assert [
        branch_of(name)
        for name in ("encoder.layer.0.weight", "vision_tower.conv1.weight", "head.weight")
    ] == ["other"] * 3
    listed = coefficient_report({name: 0.5 for name in names}, branch_of, COEFFICIENTS_PER_BRANCH)
    assert list(listed) == ["image", "text", "audio", "temperature", "all"]
    report = coefficient_report(
        {**{name: 0.5 for name in names}, "head.weight": 0.25}, branch_of, COEFFICIENTS_PER_BRANCH
    )
    assert list(report) == ["image", "text", "audio", "temperature", "other", "all"]
    assert report["other"]["count"] == 1 and report["other"]["mean"] == 0.25
    assert report["text"] == listed["text"] and report["all"]["count"] == listed["all"]["count"] + 1


def test_fixed_blend_through_the_clip_wrapper():
    with repository_stand_in() as scratch:
        un, reg = random_state(1, audio=False), random_state(2, audio=False)
        torch.save(un, scratch / "un.pt")
        torch.save(reg, scratch / "reg.pt")
        with (
            patched(clip_interpolate, build_clip=builder(audio=False)),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            fixed_blend(str(scratch / "un.pt"), str(scratch / "reg.pt"), ALPHA, "fused", {}, "cpu")
        written = torch.load(Path("fused") / "model_weights.pth")["model_state_dict"]
        coefficients = torch.load(Path("fused") / "learned_alphas.pth")
        parameters = [name for name, _ in Backbone(audio=False).named_parameters()]
        assert_roles(written, coefficients, un, reg, parameters)
        stats = json.loads((Path("fused") / "alpha_stats.json").read_text())
        assert {branch: s["count"] for branch, s in stats.items()} == {
            "image": 2,
            "text": 1,
            "temperature": 1,
            "all": 4,
        }, stats


if __name__ == "__main__":
    test_fit_through_the_audioclip_wrapper()
    test_fit_of_two_equal_endpoints_stops()
    test_branch_of_a_tensor_name()
    test_fixed_blend_through_the_clip_wrapper()
    print(
        "wrappers OK: the fit passes the expected count to the blend and stops a backbone of "
        "another size, alpha weights the un endpoint and 1 - alpha the reg endpoint through "
        "both wrappers, the buffer is the reg endpoint's, an endpoint path set on the command "
        "line is read, a branch without a tensor reports zeros"
    )
