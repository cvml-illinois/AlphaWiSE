"""The guards the paper's commands run under, beside the counts of tests/paper/test_backbone.py.

Every fusion config that names two endpoints, and every fit command of the paper's artifacts,
expects the 499 coefficients of the shipped backbone, while the fit of the smoke artifact,
which checks that the stages connect, leaves the count unchecked. The readers of a coefficient
file behind the coefficient profile, the variance decomposition and the agreement of two fits
expect the same count. The evaluation refuses a split of fewer than 7,000 samples.

    python tests/paper/test_guards.py      (or: python -m pytest tests)
"""

import shlex
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from alphawise.analysis.coefficients import ALPHAS_FILE, NUM_COEFFICIENTS  # noqa: E402
from alphawise.config import load, overrides_from_cli  # noqa: E402
from alphawise.utils.checks import ValueStop  # noqa: E402
from support import REPO, SCRIPTS, load_module, pairings, profile_module, raises  # noqa: E402

ARTIFACTS = REPO / "experiments/paper/artifacts"
FIT = "python -m alphawise.fusion.fit"


def flag_values(argv, flag):
    """The values of a repeatable command-line flag."""
    return [argv[index + 1] for index, token in enumerate(argv) if token == flag]


def fit_configurations(artifact: Path):
    """The configuration every fit command of one artifact resolves, as the fit resolves it."""
    reproduce = load_module(REPO / "experiments/paper/reproduce.py")
    for _, command, _ in reproduce.resolved_steps(load(artifact, env={})):
        if command.startswith(FIT):
            argv = shlex.split(command)
            # The commands run in the repository root; a name that is no file there is one
            # of the configs directory, which the loader finds by itself.
            configs = [
                REPO / name if (REPO / name).exists() else name
                for name in flag_values(argv, "--config")
            ]
            yield load(
                *configs, cli_overrides=overrides_from_cli(flag_values(argv, "--set")), env={}
            )


def test_fits_expect_the_backbone_count():
    assert NUM_COEFFICIENTS == 499
    paired = [load(path, env={}) for path in pairings()]
    assert len(paired) == 8, len(paired)
    assert all(cfg["fusion.expected_coefficients"] == NUM_COEFFICIENTS for cfg in paired)
    counts = {
        artifact.stem: [cfg["fusion.expected_coefficients"] for cfg in fit_configurations(artifact)]
        for artifact in sorted(ARTIFACTS.glob("*.yaml"))
    }
    fitted = {name: found for name, found in counts.items() if found}
    assert fitted.pop("smoke") == [None], "the smoke fit leaves the count unchecked"
    assert fitted and all(set(found) == {NUM_COEFFICIENTS} for found in fitted.values()), fitted


def test_coefficient_readers_expect_the_backbone_count():
    """A coefficient file of six tensors is refused by each reader: the variance decomposition,
    the agreement of two fits and, where matplotlib is installed, the coefficient profile
    reading a directory of pairs and a registry entry."""
    decomposition = load_module(SCRIPTS / "alpha_decomposition.py")
    agreement = load_module(SCRIPTS / "coefficient_agreement.py")
    alpha_profile = profile_module()
    with tempfile.TemporaryDirectory() as scratch:
        run = Path(scratch) / "normal_ewc"
        (run / "phase_1").mkdir(parents=True)
        torch.save(
            {"beta": {f"layers#{index}": torch.tensor(0.0) for index in range(6)}},
            run / "phase_1" / ALPHAS_FILE,
        )
        registry = Path(scratch) / "registry.yaml"
        registry.write_text(
            "includes: [checkpoints/registry_840.yaml]\ncheckpoints: {registry: "
            f"{{forward: {{alphawise_n_ewc: {{root: '{run}'}}}}}}}}\n"
            "artifact: {profile: {phases: [1]}}\n"
        )
        readers = [
            lambda: decomposition.learned_alphas(run / "phase_1" / ALPHAS_FILE),
            lambda: agreement.read(run, 1),
        ]
        if alpha_profile is not None:
            readers += [
                lambda: alpha_profile.load_coefficient_profile(scratch, "normal_ewc", [1]),
                lambda: alpha_profile.main(
                    [
                        "--config",
                        str(registry),
                        "--pairs",
                        "normal_ewc",
                        "--out-dir",
                        str(Path(scratch) / "figure"),
                    ]
                ),
            ]
        for read in readers:
            raises(ValueStop, read, "6 coefficients, expected 499")


def test_evaluation_floor():
    floors = {
        artifact.stem: load(artifact, env={})["eval.min_eval_samples"]
        for artifact in sorted(ARTIFACTS.glob("*.yaml"))
    }
    assert floors.pop("smoke") == 8, "the generated corpus is smaller"
    assert load(env={})["eval.min_eval_samples"] == 7000 and set(floors.values()) == {7000}, floors


if __name__ == "__main__":
    test_fits_expect_the_backbone_count()
    test_coefficient_readers_expect_the_backbone_count()
    test_evaluation_floor()
    print(
        "guards OK: every pairing and every fit of the artifacts expects 499 coefficients, the "
        "smoke fit none; the profile, the decomposition and the agreement refuse a coefficient "
        "file of another count; the evaluation floor is 7,000 samples"
    )
