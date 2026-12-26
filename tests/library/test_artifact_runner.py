"""The artifact runner, ``experiments/paper/reproduce.py``: a second run of an artifact, and the
steps of the smoke artifact.

The runner starts every step of an artifact as the artifact file declares it and cannot hand
an argument to one step. A step that writes a result stops when the result exists, so the
runner has its own ``--overwrite``, which reaches the steps through the environment; a step
whose program has no such option runs as it did.

    python tests/library/test_artifact_runner.py
"""

import contextlib
import io
import os
import shlex
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import fetch_assets  # noqa: E402

import alphawise.config as config  # noqa: E402
from alphawise.eval.runner import CSV_FIELDS  # noqa: E402
from alphawise.naming import FUSION_PAIRS  # noqa: E402
from alphawise.utils.checks import OVERWRITE_VARIABLE  # noqa: E402
from support import REPO, load_module, patched  # noqa: E402

reproduce = load_module(REPO / "experiments/paper/reproduce.py")

#: Commands that build the backbone and read a corpus, and the split that each of them reads.
SPLIT_READ = {
    "alphawise.fusion.fit": "train",
    "alphawise.eval.runner": "eval",
    "alphawise.analysis.tsne": "eval",
}

#: A variable of the caller's environment, which every step has to run under.
CALLER = "ALPHAWISE_TEST_CALLER"
#: A step that writes a result, through the three calls every writer of the repository makes.
WRITER = f"""import argparse
import os
import sys

sys.path.insert(0, {str(REPO)!r})
from alphawise.utils.checks import add_overwrite_option, check_not_replacing, run_command


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out")
    add_overwrite_option(parser, "results")
    args = parser.parse_args()
    print("started by", os.environ.get({CALLER!r}))
    check_not_replacing(args.out, args.overwrite, "the result of this step",
                        "write to another file with --out")
    with open(args.out, "a") as handle:
        handle.write("written\\n")


run_command(main)
"""


def toy_artifact(scratch: Path) -> Path:
    """An artifact of two steps: one writes a result, one is a program without the option."""
    (scratch / "writer.py").write_text(WRITER)
    rows = [("bootstrap", 0, 0), ("bootstrap", 0, 1), ("mine", 1, 0), ("mine", 1, 1)]
    (scratch / "curves.csv").write_text(
        ",".join(CSV_FIELDS)
        + "\n"
        + "".join(
            ",".join([method, "forward", "per_phase", str(train), str(scored)] + ["0.5"] * 6) + "\n"
            for method, train, scored in rows
        )
    )
    artifacts = scratch / "artifacts"
    artifacts.mkdir()
    (artifacts / "toy.yaml").write_text(
        "artifact:\n"
        "  id: toy\n"
        "  paper_ref: a result and a check of it\n"
        "  steps:\n"
        "    - name: write\n"
        f"      command: python {scratch}/writer.py --out {scratch}/result.txt\n"
        "    - name: check\n"
        "      command: python -m alphawise.eval.transfer validate\n"
        f"        --curves {scratch}/curves.csv --bootstrap-method bootstrap\n"
    )
    return artifacts


def run_artifact(artifacts: Path, *flags):
    """The runner's exit code, per step it started the program's name, the value of the
    variable it ran under, its exit code and what it printed, and what the runner printed."""
    started, real_run = [], subprocess.run

    def run(argv, cwd=None, env=None):
        result = real_run(argv, cwd=cwd, env=env, capture_output=True, text=True)
        started.append(
            (
                Path(argv[1]).name if argv[1] != "-m" else argv[2],
                (env or {}).get(OVERWRITE_VARIABLE),
                result.returncode,
                result.stdout + result.stderr,
            )
        )
        return result

    printed = io.StringIO()
    os.environ[CALLER] = "the caller"
    try:
        with (
            patched(reproduce, ARTIFACTS_DIR=artifacts),
            patched(subprocess, run=run),
            contextlib.redirect_stdout(printed),
            contextlib.redirect_stderr(printed),
        ):
            code = reproduce.main(["--artifact", "toy", *flags])
    finally:
        del os.environ[CALLER]
    return code, started, printed.getvalue()


def test_second_run_of_an_artifact():
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        artifacts, result = toy_artifact(scratch), scratch / "result.txt"
        code, started, _ = run_artifact(artifacts)
        assert code == 0 and [step[:3] for step in started] == [
            ("writer.py", None, 0),
            ("alphawise.eval.transfer", None, 0),
        ], started
        assert started[0][3] == "started by the caller\n", "a step runs in the caller's environment"
        assert result.read_text() == "written\n"

        # The second run stops at the step that would replace a result. The step prints
        # its stop as the message alone and ends with exit code 1; the runner says how its
        # user goes on, and the result is as it was.
        code, started, printed = run_artifact(artifacts)
        assert code == 1 and [step[:3] for step in started] == [("writer.py", None, 1)], started
        assert started[0][3] == (
            f"started by the caller\nthe result of this step exists already: {result}. Pass "
            f"--overwrite to replace it, or write to another file with --out.\n"
        ), started[0][3]
        assert (
            "step 'write' failed with exit code 1\nif the step stopped at a result that "
            "exists already, pass --overwrite to this command"
        ) in printed, printed
        assert result.read_text() == "written\n"

        # With the runner's option the writing step replaces, still in the caller's
        # environment, and the step whose program has no such option runs as before.
        code, started, printed = run_artifact(artifacts, "--overwrite")
        assert code == 0 and [step[:3] for step in started] == [
            ("writer.py", "1", 0),
            ("alphawise.eval.transfer", "1", 0),
        ], started
        assert started[0][3] == "started by the caller\n", started[0][3]
        assert "is internally consistent" in started[1][3], started[1][3]
        assert result.read_text() == "written\nwritten\n"

        # A dry run prints the declared commands and starts nothing, with or without it.
        for flags in (("--dry-run",), ("--dry-run", "--overwrite")):
            code, started, _ = run_artifact(artifacts, *flags)
            assert code == 0 and not started, started


def test_commands_run_from_a_checkout():
    """Every command of experiments/ imports the package of the checkout it lies in, with
    nothing installed and nothing on the import path: one interpreter, started outside the
    repository with no PYTHONPATH, runs the import section of each, and forgets the package
    and the import path between two of them, so that each has to find the package itself."""
    commands = sorted(
        path for path in (REPO / "experiments").rglob("*.py") if "def main(" in path.read_text()
    )
    assert len(commands) >= 17 and reproduce.__file__ in {str(path) for path in commands}
    driver = (
        "import runpy, sys\n"
        "kept = list(sys.path)\n"
        "for path in sys.argv[1:]:\n"
        "    for name in [name for name in sys.modules if name.split('.')[0] == 'alphawise']:\n"
        "        del sys.modules[name]\n"
        "    sys.path[:] = kept\n"
        "    runpy.run_path(path, run_name='imported')\n"
        "print(sys.modules['alphawise'].__file__)\n"
    )
    with tempfile.TemporaryDirectory() as elsewhere:
        environment = {name: value for name, value in os.environ.items() if name != "PYTHONPATH"}
        result = subprocess.run(
            [sys.executable, "-c", driver, *map(str, commands)],
            cwd=elsewhere,
            env=environment,
            capture_output=True,
            text=True,
        )
    assert result.returncode == 0, result.stderr[-600:]
    assert Path(result.stdout.split()[-1]).is_relative_to(REPO), result.stdout


def read_by(cfg, command: str) -> set:
    """Return the files of the user that the command of a step reads, derived from the command
    itself: the assets and the split of the corpus by its module, the runs by --method, the fused
    runs by --pairs, the checkpoints by --column, and the two endpoints of a fit by its config."""
    module, *tokens = shlex.split(command)[2:]
    given = defaultdict(list)
    for option, value in zip(tokens, tokens[1:]):
        given[option].append(value)
    runs = given["--method"] + [FUSION_PAIRS[p] for v in given["--pairs"] for p in v.split(",")]
    read = {cfg[f"checkpoints.registry.{given['--class-order'][0]}.{run}.root"] for run in runs}
    read |= {path for column in given["--column"] for path in column.split("=", 1)[1].split(",")}
    if module in SPLIT_READ:
        data = cfg[f"data.{SPLIT_READ[module]}"]
        read |= {f"{cfg['paths.assets_root']}/{asset}" for asset in fetch_assets.DEFAULT}
        read |= {cfg["data.ontology"], data["img_root"], data["wav_root"], data["meta_csv"]}
    if module == "alphawise.fusion.fit":
        read |= {cfg[f"fusion.source.{role}.root"] for role in ("un", "reg")}
    return read


def test_every_step_declares_the_files_of_the_user_that_it_reads():
    """The driver reports what is missing before a step from the inputs that the step declares, so
    each step declares exactly what its command reads. The smoke is left out, because it makes
    what its steps read, all but the assets, and its first command that lacks one names the
    script that fetches it."""
    for name in reproduce.artifact_names():
        if name == "smoke":
            continue
        cfg = config.load(reproduce.ARTIFACTS_DIR / f"{name}.yaml", env={})
        for step, command, declaration in reproduce.resolved_steps(cfg):
            read, declared = read_by(cfg, command), set(declaration.get("inputs", []))
            assert read <= declared, (name, step, "not declared", read - declared)
            results = f"{cfg['results.root']}/"
            unread = {entry for entry in declared - read if not entry.startswith(results)}
            assert not unread, (name, step, "declared and not read", unread)


def test_input_that_resolves_to_null_is_not_looked_for():
    """A registry entry of a custom layout declares a path and a null root, and the step that names
    the root as its input runs."""
    with tempfile.TemporaryDirectory() as scratch:
        missing = f"{scratch}/nowhere"
        assert reproduce.missing_inputs({"inputs": [None, scratch, missing]}) == [missing]


def test_first_step_of_an_artifact_names_what_it_reads():
    """No step runs before the first one of an artifact, so what the first step reads has to be
    there. The runner names every such input that is absent and starts nothing. Only the first
    step of the smoke reads nothing, since it generates the corpus."""
    for name in reproduce.artifact_names():
        cfg = config.load(reproduce.ARTIFACTS_DIR / f"{name}.yaml", env={})
        step = cfg["artifact.steps"][0]
        if "alphawise.data.synthetic" in step["command"]:
            continue
        declared = step.get("inputs", [])
        assert declared, f"{name}: the step {step['name']} declares no input"
        module = step["command"].split()[2]
        if module in SPLIT_READ:
            data = cfg[f"data.{SPLIT_READ[module]}"]
            read = [f"{cfg['paths.assets_root']}/{asset}" for asset in fetch_assets.DEFAULT]
            read += [cfg["data.ontology"], data["img_root"], data["wav_root"], data["meta_csv"]]
            if module == "alphawise.fusion.fit":
                read += [cfg[f"fusion.source.{role}.root"] for role in ("un", "reg")]
            assert set(read) <= set(declared), (name, set(read) - set(declared))
        printed = io.StringIO()
        with (
            tempfile.TemporaryDirectory() as empty,
            patched(reproduce, REPO_ROOT=Path(empty)),
            contextlib.redirect_stdout(printed),
            contextlib.redirect_stderr(printed),
        ):
            code = reproduce.run_steps([(step["name"], "python nothing.py", step)], dry_run=False)
        assert code == reproduce.EXIT_MISSING, (name, printed.getvalue())
        for entry in declared:
            assert f"\n  {entry}\n" in printed.getvalue(), (name, entry, printed.getvalue())


def test_steps_of_the_smoke_artifact():
    """The smoke's fit step reads the registry entries the smoke file declares, and every
    step of the smoke that writes a result may be run again."""
    cfg = config.load(reproduce.ARTIFACTS_DIR / "smoke.yaml", env={})
    steps = {name: shlex.split(command) for name, command, _ in reproduce.resolved_steps(cfg)}

    def values(tokens, flag):
        return [tokens[index + 1] for index, token in enumerate(tokens[:-1]) if token == flag]

    overlays = values(steps["fit"], "--config")
    assert overlays == ["configs/fusion/normal_ewc.yaml", "experiments/paper/artifacts/smoke.yaml"]
    printed = io.StringIO()
    with patched(config, _REPORTED_RESETS=set()), contextlib.redirect_stdout(printed):
        fit = config.load(
            *(REPO / overlay for overlay in overlays),
            env={},
            cli_overrides=config.overrides_from_cli(values(steps["fit"], "--set")),
        )
    assert printed.getvalue() == "", printed.getvalue()
    registry = fit["checkpoints.registry.forward"]
    assert registry["bootstrap"]["filename"] == "model_weights_epoch_1.pth"
    for method in ("normal", "ewc"):
        assert registry[method]["filename"] == "model_weights_epoch_1.pth"
        assert registry[method]["phases"] == [1]
    assert registry["alphawise_n_ewc"]["phases"] == [1]
    assert (fit["fusion.source.un.method"], fit["fusion.source.reg.method"]) == ("normal", "ewc")

    assert "--overwrite-bootstrap" in steps["bootstrap"]
    for name in ("train[normal]", "train[ewc]", "fit", "eval"):
        assert "--overwrite" in steps[name], (name, steps[name])


if __name__ == "__main__":
    test_second_run_of_an_artifact()
    test_commands_run_from_a_checkout()
    test_every_step_declares_the_files_of_the_user_that_it_reads()
    test_input_that_resolves_to_null_is_not_looked_for()
    test_first_step_of_an_artifact_names_what_it_reads()
    test_steps_of_the_smoke_artifact()
    print(
        "artifact runner OK: a second run stops at the step that would replace a result, "
        "with the message alone, and the runner names its --overwrite, which lets the "
        "writing steps replace and leaves a step without the option as it was; every step "
        "runs in the caller's environment; every command of experiments/ runs from a "
        "checkout; every step declares what its command reads, and the runner names what the "
        "first one lacks; the smoke's fit step reads the smoke's registry"
    )
