"""Where a run's checkpoints are read from: a path template with {phase}, a null filename that
takes the highest epoch and at phase 0 the file the trainer takes for a bootstrap, and a clear
stop when no checkpoint is there, when an endpoint names no location, when a template names
one file for several phases and when a pairing would not follow the registry entry it is named
after, in the fit and in every other reader; the guard of the shared bootstrap and a replaced
bootstrap that an older file could shadow; the guard of a task phase's checkpoint, a phase
folder that holds two epoch counts, and the start of a resumed run; every experiment script
reading endpoints and registry entries that are declared by a template alone; and the README
chain at an epoch count other than the paper's.

    python tests/library/test_paths.py      (or: python -m pytest tests)
"""

import contextlib
import io
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

import alphawise.eval.runner as runner  # noqa: E402
import alphawise.fusion.fit as fit  # noqa: E402
from alphawise.analysis.coefficients import ALPHAS_FILE, alphas_files  # noqa: E402
from alphawise.config import ConfigStop, load  # noqa: E402
from alphawise.naming import METHOD_LABELS  # noqa: E402
from alphawise.utils.checks import FileNotFoundStop, KeyStop, ValueStop  # noqa: E402
from alphawise.utils.paths import checkpoint_dir, phase_checkpoint, resolve_bootstrap  # noqa: E402
from support import (  # noqa: E402
    ENDPOINT_SCRIPTS,
    REGISTRY,
    SCRIPTS,
    Resolved,
    blend_script_endpoints,
    decomposition_files,
    endpoint_script_main,
    load_module,
    merge_script_endpoints,
    patched,
    profile_files,
    profile_module,
    raises,
    repository_stand_in,
    trace,
    train,
)

#: A fixed coefficient reads no data and fits nothing.
NO_DATA = ["--set", "fusion.alpha=0.5", "--set", "fusion.fit.epochs=0"]


def test_phase_checkpoint():
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        (root / "phase_3").mkdir()
        for epoch in (2, 10, 9):
            (root / "phase_3" / f"model_weights_epoch_{epoch}.pth").touch()
        (root / "phase_3" / "model_weights.pth").touch()
        assert phase_checkpoint(root, 3, None) == root / "phase_3/model_weights_epoch_10.pth"
        assert phase_checkpoint(root, 3, "x.pth") == root / "phase_3/x.pth"
        assert phase_checkpoint(root, 3, "") == root / "phase_3", (
            "only a null file name looks at the disk"
        )
        assert phase_checkpoint(root, 4, None) is None
        template = "/runs/ft/task{phase}/final.pt"
        assert phase_checkpoint(None, 5, None, template) == Path("/runs/ft/task5/final.pt")
        assert phase_checkpoint(root, 5, "x.pth", template) == Path("/runs/ft/task5/final.pt")
        assert phase_checkpoint(None, 5, None, "/runs/task{phase}/epoch_{phase}.pt") == Path(
            "/runs/task5/epoch_5.pt"
        ), "every {phase} of a template is the phase number"
        assert checkpoint_dir(root, 3) == root / "phase_3"
        assert checkpoint_dir(root, 5, template) == Path("/runs/ft/task5")
        # At phase 0 a null filename reads the bootstrap as the trainer does: the highest
        # epoch, unless a plain model_weights.pth is there.
        (root / "phase_0").mkdir()
        (root / "phase_0" / "model_weights_epoch_4.pth").touch()
        assert phase_checkpoint(root, 0, None) == root / "phase_0/model_weights_epoch_4.pth"
        (root / "phase_0" / "model_weights.pth").touch()
        assert phase_checkpoint(root, 0, None) == root / "phase_0/model_weights.pth"
        source = {"filename": None, "un": {"root": root}, "reg": {"root": None, "path": None}}
        raises(
            FileNotFoundStop,
            lambda: fit.endpoint_path(source, "un", 4),
            f"no model_weights_epoch_<N>.pth found under {root / 'phase_4'}",
            "fusion.source.filename: null",
            "Train phase 4 of that run first",
            "--set fusion.source.un.root=<the run directory that holds it>",
        )
        raises(
            ValueError,
            lambda: fit.endpoint_path(source, "reg", 4),
            "fusion.source.reg declares neither root nor path",
            "fusion.source.reg.root",
            "fusion.source.reg.path",
        )
        # A template whose file is not there stops with the key that names it.
        source["reg"] = {"root": None, "path": f"{root}/task{{phase}}.pt"}
        raises(
            FileNotFoundStop,
            lambda: fit.endpoint_path(source, "reg", 4),
            f"fusion.source.reg.path names {root}/task4.pt for phase 4",
            "that file was not found",
            "--set fusion.source.reg.path=<path with {phase}",
        )
        (root / "task4.pt").touch()
        assert fit.endpoint_path(source, "reg", 4) == root / "task4.pt"


def fit_endpoints(*argv):
    """The two checkpoints the fit's main builds its blend from, per phase."""
    read = []

    class Endpoints:
        def __init__(self, endpoint_un, endpoint_reg, **kwargs):
            read.append((Path(endpoint_un), Path(endpoint_reg), kwargs["expected_count"]))
            self.beta = torch.nn.ParameterDict()

        def eval(self):
            return self

        def materialize(self):
            return {}

        def alphas(self):
            return {}

        def alpha_report(self):
            return {}

    # The tests call this for one run directory again and again to see what is read.
    with patched(fit, TensorWiseInterpolation=Endpoints), contextlib.redirect_stdout(io.StringIO()):
        fit.main([*argv, *NO_DATA, "--overwrite"])
    return read


def test_fit_endpoints_of_ones_own():
    """Endpoints named by a template or by the highest epoch, and the count check passed on."""
    with repository_stand_in() as scratch:
        un, reg = scratch / "un", scratch / "reg"
        for p in (1, 2):
            (reg / f"phase_{p}").mkdir(parents=True)
            for epoch in (3, 12):
                (reg / f"phase_{p}" / f"model_weights_epoch_{epoch}.pth").touch()
            (un / f"task{p}").mkdir(parents=True)
            for file in (un / f"task{p}/final.pt", reg / f"task{p}.pt"):
                file.touch()
        for file in (un / "final.pt", reg / "final.pt"):
            file.touch()
        overlay = scratch / "mine.yaml"
        overlay.write_text(
            "includes: [fusion/_base.yaml]\n"
            "fusion:\n"
            "  source:\n"
            f"    un: {{method: mine, path: '{un}/task{{phase}}/final.pt'}}\n"
            f"    reg: {{method: other, root: {reg}}}\n"
            "    filename: null\n"
            "  expected_coefficients: null\n"
        )
        read = fit_endpoints("--config", str(overlay), "--out-dir", "fused", "--phases", "1,2")
        assert read == [
            (un / f"task{p}/final.pt", reg / f"phase_{p}/model_weights_epoch_12.pth", None)
            for p in (1, 2)
        ], read
        # The shipped pairing passes the count of the shipped backbone.
        assert (
            fit_endpoints(
                "--config", "fusion/normal_ewc.yaml", "--out-dir", "fused", "--phases", "1"
            )[0][2]
            == 499
        )
        # Both endpoints of a shipped pairing named by templates on the command line.
        templates = (
            "--set",
            f"fusion.source.un.path={un}/task{{phase}}/final.pt",
            "--set",
            f"fusion.source.reg.path={reg}/task{{phase}}.pt",
        )
        assert fit_endpoints(
            "--config", "fusion/normal_ewc.yaml", "--out-dir", "fused", "--phases", "2", *templates
        )[0][:2] == (un / "task2/final.pt", reg / "task2.pt")
        # A template without {phase} is one file, in either role: read for one phase, also
        # when that phase is asked for twice, and refused for two.
        for index, (role, file) in enumerate((("un", un / "final.pt"), ("reg", reg / "final.pt"))):
            one_file = (
                "--config",
                str(overlay),
                "--out-dir",
                "fused",
                "--set",
                f"fusion.source.{role}.path={file}",
            )
            assert fit_endpoints(*one_file, "--phases", "2")[0][index] == file
            assert [read[index] for read in fit_endpoints(*one_file, "--phases", "2,2")] == [
                file,
                file,
            ]
            raises(
                ValueStop,
                lambda: fit_endpoints(*one_file, "--phases", "1,2"),
                f"fusion.source.{role}.path",
                "one file for the phases [1, 2]",
                "{phase}",
                "or read one phase at a time",
            )
        # A template whose file is missing names its key, where torch would name the file alone.
        raises(
            FileNotFoundStop,
            lambda: fit_endpoints("--config", str(overlay), "--out-dir", "fused", "--phases", "3"),
            f"fusion.source.un.path names {un}/task3/final.pt for phase 3",
            "--set fusion.source.un.path=<path with {phase} for the phase number>",
        )
        # No pairing: the endpoints name no location.
        raises(
            ValueError,
            lambda: fit_endpoints(
                "--config", "fusion/_base.yaml", "--out-dir", "fused", "--phases", "1"
            ),
            "fusion.source.un declares neither root nor path",
        )
        # An overlay that does not include the base of the fit has no fusion.fit block.
        bare = scratch / "bare.yaml"
        bare.write_text("train: {epochs: 1}\n")
        raises(
            ConfigStop,
            lambda: fit.main(["--config", str(bare), "--out-dir", "fused"]),
            "no fusion.fit block",
            "--config with includes: [fusion/_base.yaml]",
        )


def test_registry_of_ones_own():
    """A registry entry by template, given on the evaluation runner's command line, and the
    bootstrap of the merging rules read through the registry like the evaluation reads it."""
    with repository_stand_in() as scratch:
        for p in (1, 2):
            (scratch / f"task{p}").mkdir()
            (scratch / f"task{p}" / "final.pt").touch()
        seen, built = {}, []

        def evaluate_entry(
            entry, method, datasets, train_phases, settings, device, seen_only=False
        ):
            seen.update(entry=entry, phases=tuple(train_phases), floor=settings.min_eval_samples)
            return []

        def phase_datasets(settings, class_order):
            built.append(class_order)
            return {}

        def evaluate_mine(*argv):
            stand_ins = {"phase_datasets": phase_datasets, "evaluate_entry": evaluate_entry}
            with patched(runner, **stand_ins), contextlib.redirect_stdout(io.StringIO()):
                runner.main(
                    [
                        "--config",
                        "checkpoints/registry_840.yaml",
                        "--method",
                        "mine",
                        "--class-order",
                        "forward",
                        "--out",
                        "x.csv",
                        "--overwrite",
                        *argv,
                    ]
                )

        evaluate_mine(
            "--set",
            f"checkpoints.registry.forward.mine.path={scratch}/task{{phase}}/final.pt",
            "--set",
            "checkpoints.registry.forward.mine.phases=[1, 2, 3]",
            "--set",
            "eval.min_eval_samples=0",
        )
        entry = seen["entry"]
        assert seen["floor"] == 0 and seen["phases"] == (1, 2, 3), seen
        assert entry.root is None and entry.phases == (1, 2, 3)
        assert [runner.resolve_checkpoint(entry, p) for p in (1, 2, 3)] == [
            scratch / "task1/final.pt",
            scratch / "task2/final.pt",
            None,
        ]
        # A template without {phase} is one file: evaluated for one phase, refused for two.
        one_file = (
            "--set",
            f"checkpoints.registry.forward.mine.path={scratch}/task1/final.pt",
            "--set",
            "checkpoints.registry.forward.mine.phases=[1, 2]",
        )
        assert built == ["forward"]
        raises(
            ValueError,
            lambda: evaluate_mine(*one_file),
            "checkpoints.registry.forward.mine.path",
            "one file for the phases [1, 2]",
        )
        assert built == ["forward"], "the stop comes before the evaluation data is built"
        evaluate_mine(*one_file, "--phases", "2")
        assert seen["phases"] == (2,) and runner.resolve_checkpoint(seen["entry"], 2) == (
            scratch / "task1/final.pt"
        )
        raises(
            runner.EvalDataTooSmall,
            lambda: runner.assert_sample_floor({}, "forward", 7000),
            "eval.min_eval_samples",
            "--set eval.min_eval_samples=0",
        )
        empty = load(
            "checkpoints/registry_840.yaml",
            env={},
            cli_overrides={"checkpoints.registry.forward.empty.phases": [1]},
        )
        raises(
            ValueStop,
            lambda: runner.registry_entry(empty, "empty", "forward"),
            "checkpoints.registry.forward.empty declares neither root nor path",
            "checkpoints.registry.forward.empty.root",
            "checkpoints.registry.forward.empty.path",
        )
        raises(
            KeyStop,
            lambda: runner.registry_entry(empty, "no_such_run", "forward"),
            "checkpoints.registry.forward has no method",
            "no_such_run",
            "alphawise_n_ewc",
            "or declare the run of",
            "under checkpoints.registry.forward.",
        )
        raises(
            KeyStop,
            lambda: runner.registry_entry(empty, "mine", "sideways"),
            "checkpoints.registry has no class order",
            "sideways",
            "forward",
        )
        # An entry that is a string, one without phases and one that writes them as a string.
        text = load(
            "checkpoints/registry_840.yaml",
            env={},
            cli_overrides={"checkpoints.registry.forward.text": "runs/task{phase}.pt"},
        )
        raises(
            ValueStop,
            lambda: runner.registry_entry(text, "text", "forward"),
            "checkpoints.registry.forward.text is 'runs/task{phase}.pt'",
            "a registry entry is a mapping",
            "forward.text.path",
            "forward.text.phases",
        )
        bare = load(
            "checkpoints/registry_840.yaml",
            env={},
            cli_overrides={"checkpoints.registry.forward.bare.path": "runs/task{phase}.pt"},
        )
        raises(
            ValueStop,
            lambda: runner.registry_entry(bare, "bare", "forward"),
            "checkpoints.registry.forward.bare.phases is None",
            "[1, 2, 3]",
        )
        written = load(
            "checkpoints/registry_840.yaml",
            env={},
            cli_overrides={
                "checkpoints.registry.forward.bare.path": "runs/task{phase}.pt",
                "checkpoints.registry.forward.bare.phases": "1,2,3",
            },
        )
        raises(
            ValueStop,
            lambda: runner.registry_entry(written, "bare", "forward"),
            "checkpoints.registry.forward.bare.phases is '1,2,3'",
            "[1, 2, 3]",
        )
        raises(
            ConfigStop,
            lambda: runner.registry_entry(load(env={}), "mine", "forward"),
            "no checkpoints.registry",
            "--config checkpoints/registry_840.yaml",
        )

        state_dicts = load_module(SCRIPTS / "state_dicts.py")
        boot = scratch / "checkpoints/bootstrap/forward/phase_0"
        boot.mkdir(parents=True)
        cfg = load("checkpoints/registry_840.yaml", env={})
        raises(
            FileNotFoundError,
            lambda: state_dicts.load_bootstrap(cfg),
            "no phase-0 bootstrap under",
            "bootstrap/forward",
        )
        for epoch in (20, 9):
            torch.save(
                {"model_state_dict": {"w": torch.full((1,), float(epoch))}},
                boot / f"model_weights_epoch_{epoch}.pth",
            )
        assert float(state_dicts.load_bootstrap(cfg)["w"]) == 20.0
        # A plain model_weights.pth beside them is the file the trainer starts phase 1 from,
        # and the registry's null filename reads the same one.
        torch.save({"model_state_dict": {"w": torch.zeros(1)}}, boot / "model_weights.pth")
        entry = runner.registry_entry(cfg, "bootstrap", "forward")
        registered = runner.resolve_checkpoint(entry, 0)
        assert registered == resolve_bootstrap(cfg, "forward") and registered.samefile(
            boot / "model_weights.pth"
        )
        assert float(state_dicts.load_bootstrap(cfg)["w"]) == 0.0


def test_scripts_read_templates():
    """Endpoints and registry entries declared by a path template alone, with no run
    directory, are read by every experiment script that needs their files."""
    with repository_stand_in() as scratch:
        pairing = scratch / "pairing.yaml"
        pairing.write_text(
            "includes: [fusion/_base.yaml]\n"
            "fusion:\n"
            "  source:\n"
            f"    un: {{method: mine, path: '{scratch}/ft/task{{phase}}/final.pt'}}\n"
            f"    reg: {{method: other, path: '{scratch}/ewc/task{{phase}}.pt'}}\n"
        )
        phases = (1, 2)
        endpoints = [
            (scratch / f"ft/task{p}/final.pt", scratch / f"ewc/task{p}.pt") for p in phases
        ]
        for file in (file for pair in endpoints for file in pair):
            file.parent.mkdir(parents=True, exist_ok=True)
            file.touch()
        for name in ("barrier", "compute_cost", "granularity", "matched_updates"):
            read = blend_script_endpoints(name, pairing, phases)
            assert [(un, reg) for un, reg, _ in read] == endpoints, (name, read)
        for name in ("fisher_merge", "magmax", "task_arithmetic", "ties_merge"):
            read = merge_script_endpoints(name, pairing, phases)
            assert list(zip(read[0::2], read[1::2])) == endpoints, (name, read)
        # MagMax on the plastic trajectory reads the un endpoint of every phase up to the one
        # asked for, once each, whichever phases are asked for and in whichever order.
        trajectory = [un for un, _ in endpoints]
        for asked in (phases, (2,), (2, 1)):
            assert merge_script_endpoints("magmax", pairing, asked, "--trajectory") == trajectory, (
                asked
            )

        # A fused run in a layout of its own: its coefficient files are beside its checkpoints.
        registry = scratch / "registry.yaml"
        template = f"{scratch}/fused/task{{phase}}/model.pt"
        registry.write_text(
            "includes: [checkpoints/registry_840.yaml]\n"
            "checkpoints:\n"
            "  registry:\n"
            "    forward:\n"
            f"      alphawise_n_ewc: {{root: null, path: '{template}'}}\n"
            f"      by_template_alone: {{path: '{template}'}}\n"
            "      nowhere: {phases: [1]}\n"
        )
        files = [scratch / f"fused/task{p}" / ALPHAS_FILE for p in phases]
        cfg = load(registry, env={})
        key = "checkpoints.registry.forward.alphawise_n_ewc"
        decomposition = load_module(SCRIPTS / "alpha_decomposition.py")
        # Not fitted yet: the stop names the entry, the file it looked for and the two keys.
        for read in (
            lambda: alphas_files(cfg, "alphawise_n_ewc", "forward", [1]),
            lambda: decomposition_files(
                decomposition, registry, "forward", "alphawise_n_ewc", phases
            ),
        ):
            raises(
                FileNotFoundError,
                read,
                f"{key}: no coefficient file at {files[0]}",
                f"{key}.root",
                f"{key}.path",
            )
        for file in files:
            file.parent.mkdir(parents=True)
            file.touch()
        assert alphas_files(cfg, "alphawise_n_ewc", "forward", phases) == files
        assert alphas_files(cfg, "by_template_alone", "forward", iter(phases)) == files
        raises(
            ValueError,
            lambda: alphas_files(cfg, "nowhere", "forward", [1]),
            "checkpoints.registry.forward.nowhere declares neither root nor path",
            "checkpoints.registry.forward.nowhere.root",
        )
        raises(
            KeyError,
            lambda: alphas_files(cfg, "no_such_run", "forward", [1]),
            "checkpoints.registry.forward has no method",
            "no_such_run",
            "alphawise_n_ewc",
        )
        assert (
            decomposition_files(decomposition, registry, "forward", "alphawise_n_ewc", phases)
            == files
        )
        if profile_module() is not None:  # the coefficient profile needs matplotlib
            assert profile_files(registry, "forward", ["normal_ewc"], phases) == (
                files,
                [(METHOD_LABELS["alphawise_n_ewc"], phases)],
            )

        # The retrieval example names the template when its file is missing, and loads the
        # file when it is there.
        example = load_module(SCRIPTS / "retrieval_example.py")
        loaded = []

        def load_checkpoint(path, device):
            loaded.append(path)
            raise Resolved

        def run_example():
            stand_ins = {
                "phase_datasets": lambda *a, **k: {},
                "locate": lambda *a, **k: {},
                "load_checkpoint": load_checkpoint,
            }
            with patched(example, **stand_ins), contextlib.redirect_stdout(io.StringIO()):
                example.main(
                    [
                        "--config",
                        str(registry),
                        "--method",
                        "alphawise_n_ewc",
                        "--search",
                        "--train-phase",
                        "2",
                        "--out",
                        "example.json",
                    ]
                )

        raises(
            FileNotFoundError, run_example, "alphawise_n_ewc: no phase-2 checkpoint under", template
        )
        (scratch / "fused/task2/model.pt").touch()
        raises(Resolved, run_example)
        assert loaded == [scratch / "fused/task2/model.pt"]


def test_pairing_follows_its_registry_entry():
    """A registry entry declared by a path template is not what a pairing reads while the
    pairing still names the entry's run directory: the fit stops, and with the line its
    message gives, the endpoint reads the entry's files."""
    with repository_stand_in() as scratch:
        (scratch / "runs").mkdir()
        (scratch / "runs/task1.pt").touch()
        pairing = ("--config", "fusion/normal_ewc.yaml", "--out-dir", "fused", "--phases", "1")
        for index, (role, method) in enumerate((("un", "normal"), ("reg", "ewc"))):
            key = f"checkpoints.registry.forward.{method}"
            declared = ("--set", f"{key}.path={scratch}/runs/task{{phase}}.pt")
            follow = f"fusion.source.{role}.path=${{{key}.path}}"
            raises(
                ValueError,
                lambda: fit_endpoints(*pairing, *declared),
                f"fusion.source.{role}.method names the registry entry {key}",
                f"{key}.path",
                f"fusion.source.{role}.path is not set",
                f"--set '{follow}'",
                f"or give fusion.source.{role}.method a name of its own",
            )
            assert fit_endpoints(*pairing, *declared, "--set", follow)[0][index] == (
                scratch / "runs/task1.pt"
            )
            # An endpoint under a name of the user's own is no registry entry: it reads its root.
            own = ("--set", f"fusion.source.{role}.method=mine")
            assert fit_endpoints(*pairing, *declared, *own)[0][index] == Path(
                f"checkpoints/{method}_forward/phase_1/model_weights_epoch_30.pth"
            )


def test_other_readers_check_before_they_read():
    """The eight experiment scripts, the two readers of coefficient files, the retrieval
    example, the soup and the held-out loss make the checks the fit makes: a template that
    names one file for several phases stops, and so does a pairing that would not follow its
    registry entry."""
    with repository_stand_in() as scratch:
        pairing = scratch / "pairing.yaml"
        pairing.write_text(
            "includes: [fusion/_base.yaml]\n"
            "fusion:\n"
            "  source:\n"
            f"    un: {{method: mine, path: '{scratch}/ft/task{{phase}}.pt'}}\n"
            f"    reg: {{method: other, path: '{scratch}/ewc/task{{phase}}.pt'}}\n"
        )
        entries = {
            "un": "checkpoints.registry.forward.normal",
            "reg": "checkpoints.registry.forward.ewc",
        }
        for name in ENDPOINT_SCRIPTS:
            phases = (2,) if name == "compute_cost" else (1, 2)
            raises(Resolved, lambda: endpoint_script_main(name, pairing, phases))
            for role in ("un", "reg"):
                one_file = ("--set", f"fusion.source.{role}.path={scratch}/final.pt")
                if name == "compute_cost":  # it reads one phase, and one file is what that takes
                    raises(Resolved, lambda: endpoint_script_main(name, pairing, phases, *one_file))
                    continue
                raises(
                    ValueError,
                    lambda: endpoint_script_main(name, pairing, phases, *one_file),
                    f"fusion.source.{role}.path",
                    "one file for the phases [1, 2]",
                )
            for role, entry in entries.items():
                declared = ("--set", f"{entry}.path={scratch}/ft/task{{phase}}.pt")
                raises(
                    ValueStop,
                    lambda: endpoint_script_main(name, "fusion/normal_ewc.yaml", phases, *declared),
                    f"fusion.source.{role}.method names the registry entry {entry}",
                )
        # A configuration without the fusion block stops each of them before it reads a key of it.
        # No phase flag is given: a script that takes its phases from fusion.phases when none are
        # asked for reads that key first, so a check made behind it is a check made too late.
        bare = scratch / "bare.yaml"
        bare.write_text("train: {epochs: 1}\n")
        bare_calls = {
            **ENDPOINT_SCRIPTS,
            "heldout_loss": ("--method", "mine", "--out", "heldout.json"),
            "soup": ("--out-dir", "soups"),
        }
        for name, flags in bare_calls.items():
            script = load_module(SCRIPTS / f"{name}.py")
            raises(
                ConfigStop,
                lambda: script.main(["--config", str(bare), *flags]),
                "no fusion.fit block",
                "--config with includes: [fusion/_base.yaml]",
            )
        # MagMax on the plastic trajectory reads the un endpoint at every phase up to the largest
        # one asked for, whichever phases are asked for, and never the reg endpoint.
        for asked in ((2,), (1, 2), (2, 1)):
            sequential = (pairing, asked, "--trajectory", "--set")
            raises(
                ValueError,
                lambda: endpoint_script_main(
                    "magmax", *sequential, f"fusion.source.un.path={scratch}/final.pt"
                ),
                "fusion.source.un.path",
                "one file for the phases [1, 2]",
                "or read one phase at a time",
            )
            raises(
                Resolved,
                lambda: endpoint_script_main(
                    "magmax", *sequential, f"fusion.source.reg.path={scratch}/final.pt"
                ),
            )

        # A fused run whose registry entry names one file: its coefficient file is read for
        # one phase and refused for two, by each reader of coefficient files.
        registry = scratch / "registry.yaml"
        registry.write_text(
            "includes: [checkpoints/registry_840.yaml]\n"
            "checkpoints:\n"
            "  registry:\n"
            "    forward:\n"
            f"      alphawise_n_ewc: {{root: null, path: '{scratch}/fused/model.pt'}}\n"
            f"      flat: {{path: '{scratch}/flat/task{{phase}}.pt'}}\n"
            f"      by_phase: {{path: '{scratch}/by_phase/task{{phase}}.pt', phases: [1, 2]}}\n"
        )
        (scratch / "fused").mkdir()
        for name in ("model.pt", ALPHAS_FILE):
            (scratch / "fused" / name).touch()
        (scratch / "by_phase").mkdir()
        for phase in (1, 2):
            (scratch / f"by_phase/task{phase}.pt").touch()
        cfg = load(registry, env={})
        key = "checkpoints.registry.forward.alphawise_n_ewc.path"
        decomposition = load_module(SCRIPTS / "alpha_decomposition.py")
        readers = [
            lambda phases: alphas_files(cfg, "alphawise_n_ewc", "forward", phases),
            lambda phases: decomposition_files(
                decomposition, registry, "forward", "alphawise_n_ewc", phases
            ),
        ]
        if profile_module() is not None:  # the coefficient profile needs matplotlib
            readers.append(
                lambda phases: profile_files(registry, "forward", ["normal_ewc"], phases)[0]
            )
        for read in readers:
            assert read((2,)) == [scratch / "fused" / ALPHAS_FILE]
            raises(
                ValueError,
                lambda: read((1, 2)),
                key,
                "one file for the phases [1, 2]",
                "or read one phase at a time",
            )
        # With {phase} in the file name alone every phase shares a folder, and a folder holds
        # one coefficient file.
        raises(
            ValueStop,
            lambda: alphas_files(cfg, "flat", "forward", (1, 2)),
            "checkpoints.registry.forward.flat.path",
            "the phases [1, 2] in one folder",
            "or read one phase at a time",
        )

        example = load_module(SCRIPTS / "retrieval_example.py")

        def loaded(path, device):
            raise Resolved

        def run_example(*train_phases):
            stand_ins = {
                "phase_datasets": lambda *a, **k: {},
                "locate": lambda *a, **k: {},
                "load_checkpoint": loaded,
            }
            with patched(example, **stand_ins), contextlib.redirect_stdout(io.StringIO()):
                example.main(
                    [
                        "--config",
                        str(registry),
                        "--method",
                        "alphawise_n_ewc",
                        "--search",
                        "--out",
                        "example.json",
                        *(arg for phase in train_phases for arg in ("--train-phase", str(phase))),
                    ]
                )

        raises(Resolved, lambda: run_example(2))
        raises(ValueError, lambda: run_example(1, 2), key, "one file for the phases [1, 2]")

        # The soup and the held-out loss read registry entries phase by phase as well, and check
        # every entry they are given: here the second one names one file.
        def stop(*args, **kwargs):
            raise Resolved

        class Roots:
            from_config = staticmethod(stop)

        fused = ("--config", "fusion/_base.yaml", "--config", str(registry))
        commands = (
            (
                "soup",
                {"load_state_dict": stop},
                (*fused, "--methods", "by_phase,alphawise_n_ewc", "--out-dir", "soups", "--phases"),
            ),
            (
                "heldout_loss",
                {"DataRoots": Roots},
                (
                    *fused,
                    "--method",
                    "by_phase",
                    "--method",
                    "alphawise_n_ewc",
                    "--out",
                    "heldout.json",
                    "--phases",
                ),
            ),
        )
        for name, stand_ins, argv in commands:
            script = load_module(SCRIPTS / f"{name}.py")
            with patched(script, **stand_ins), contextlib.redirect_stdout(io.StringIO()):
                raises(Resolved, lambda: script.main([*argv, "2"]))
                raises(
                    ValueError,
                    lambda: script.main([*argv, "1,2"]),
                    key,
                    "one file for the phases [1, 2]",
                )


def test_stale_bootstrap_stops():
    """Replacing a bootstrap with a run of fewer epochs stops while the old file is beside it,
    since the lookup would keep starting phase 1 from the old file."""
    with repository_stand_in():
        records, stop = train("--method", "bootstrap", "--class-order", "forward")
        first = records[0]["wrote"]
        assert first.name == "model_weights_epoch_30.pth", first
        shorter = (
            "--method",
            "bootstrap",
            "--class-order",
            "forward",
            "--overwrite-bootstrap",
            "--set",
            "train.epochs=2",
        )
        records, stop = train(*shorter)
        assert not records and stop is not None, stop
        assert f"holds {first.name}" in str(stop) and "Move it out" in str(stop), stop
        first.rename(first.parent.parent / first.name)
        records, stop = train(*shorter)
        assert stop is None and records[0]["wrote"].name == "model_weights_epoch_2.pth", stop
        assert resolve_bootstrap(load(env={}), "forward") == records[0]["wrote"]
        (records[0]["wrote"].parent / "model_weights.pth").touch()
        records, stop = train(*shorter)
        assert not records and "holds model_weights.pth" in str(stop), stop


def test_bootstrap_guard():
    """--method bootstrap refuses to replace an existing bootstrap unless told to."""
    with repository_stand_in() as scratch:
        records, stop = train("--method", "bootstrap", "--class-order", "forward")
        assert stop is None and len(records) == 1, stop
        first = records[0]["wrote"]
        again, stop = train("--method", "bootstrap", "--class-order", "forward")
        assert not again and stop is not None and str(first) in str(stop), stop
        replaced, stop = train(
            "--method", "bootstrap", "--class-order", "forward", "--overwrite-bootstrap"
        )
        assert stop is None and [r["wrote"] for r in replaced] == [first], stop
        # A bootstrap the configuration resolves elsewhere, here a declared one, is
        # protected as well, although this run's own target does not exist yet.
        declared, stop = train(
            "--config",
            str(REGISTRY),
            "--method",
            "bootstrap",
            "--class-order",
            "reverse",
            "--set",
            f"checkpoints.bootstrap.reverse={first}",
        )
        assert not declared and stop is not None and str(first) in str(stop), stop
        # The maintainers' case: ALPHAWISE_BOOTSTRAP names a tree that already holds one.
        os.environ["ALPHAWISE_BOOTSTRAP"] = str(scratch / "published")
        records, stop = train("--method", "bootstrap", "--class-order", "forward")
        assert stop is None and len(records) == 1, stop
        again, stop = train("--method", "bootstrap", "--class-order", "forward")
        assert not again and str(records[0]["wrote"]) in str(stop), stop


def test_task_checkpoint_guard():
    """A task phase whose checkpoint exists stops the run before anything trains, unless
    --overwrite is passed; an interrupted trajectory resumes without the option, and the
    files a method keeps beside its checkpoint are no obstacle."""
    forward = ("--class-order", "forward")
    with repository_stand_in():
        train("--method", "bootstrap", *forward)
        records, stop = train("--method", "normal", *forward, "--phases", "1,2")
        assert stop is None and [r["phase"] for r in records] == [1, 2], stop
        wrote = [r["wrote"] for r in records]
        # A rerun under another setting would replace both files.
        rerun = (
            "--method",
            "normal",
            *forward,
            "--phases",
            "1,2",
            "--set",
            "continual.memory.size=2000",
        )
        raises(
            FileExistsError,
            lambda: train(*rerun),
            f"the phase-1 checkpoint of this run exists already: {wrote[0]}",
            "Pass --overwrite to replace it",
            "--phases",
            "--checkpoint-root",
        )
        # The stop comes before the first phase of the list trains, whichever phase exists.
        raises(
            FileExistsError,
            lambda: train("--method", "normal", *forward, "--phases", "2,3"),
            f"the phase-2 checkpoint of this run exists already: {wrote[1]}",
        )
        assert not (wrote[1].parent.parent / "phase_3").exists()
        # Also when the phase that exists is not the first of the list: nothing is trained.
        aside = wrote[0].rename(wrote[0].with_name("moved_aside.pth"))
        raises(
            FileExistsError,
            lambda: train("--method", "normal", *forward, "--phases", "1,2"),
            f"the phase-2 checkpoint of this run exists already: {wrote[1]}",
        )
        assert not wrote[0].exists(), "phase 1 was not trained before the stop"
        aside.rename(wrote[0])
        replaced, stop = train(*rerun, "--overwrite")
        assert stop is None and [r["wrote"] for r in replaced] == wrote, stop
        # A file a method keeps beside its checkpoint is not a checkpoint of the lookup.
        (wrote[1].parent.parent / "phase_3").mkdir()
        (wrote[1].parent.parent / "phase_3" / "model_weights_pruned.pth").touch()
        resumed, stop = train("--method", "normal", *forward, "--phases", "3,4")
        assert stop is None and [r["phase"] for r in resumed] == [3, 4], stop
        assert resumed[0]["start"] == str(wrote[1]) and resumed[1]["start"] == str(
            resumed[0]["wrote"]
        )


def test_two_epoch_counts_in_one_phase_folder():
    """A run of another epoch count in the phase folder a run writes to: the trainer stops
    when that file is of a higher count than the one it writes, which a reader of the highest
    epoch would take in its place, in the folder of any phase of the run, and trains beside a
    lower one; the next phase starts from the file of the configured count; evaluation and
    fusion read the highest epoch file of a folder, or the file that is named."""
    forward = ("--class-order", "forward")
    with repository_stand_in():
        train("--method", "bootstrap", *forward)
        records, _ = train("--method", "normal", *forward, "--phases", "1")
        old = records[0]["wrote"]
        assert old.name == "model_weights_epoch_30.pth"
        shorter = ("--method", "normal", *forward, "--phases", "1", "--set", "train.epochs=2")
        for flags in ((), ("--overwrite",)):
            records, stop = train(*shorter, *flags)
            assert not records and stop is not None, stop
            for needle in (
                f"{old.parent} holds {old.name}, of a higher epoch count than the "
                f"model_weights_epoch_2.pth this run writes",
                f"Move every such file out of {old.parent}",
                "--checkpoint-root",
                "--overwrite does not help here",
            ):
                assert needle in str(stop), (needle, stop)
        # The stop looks into the folder of every phase of the list before the first trains.
        second = old.parent.parent.parent / "lwf_forward/phase_2"
        second.mkdir(parents=True)
        (second / old.name).touch()
        records, stop = train(
            "--method", "lwf", *forward, "--phases", "1,2", "--set", "train.epochs=2"
        )
        assert not records and f"{second} holds {old.name}, of a higher epoch count" in str(stop)
        # Also when only the first phase of the list holds such a file, and the last is clean.
        first = old.parent.parent.parent / "icarl_forward/phase_1"
        first.mkdir(parents=True)
        (first / old.name).touch()
        records, stop = train(
            "--method", "icarl", *forward, "--phases", "1,2", "--set", "train.epochs=2"
        )
        assert not records and f"{first} holds {old.name}, of a higher epoch count" in str(stop)

        # The other way round: two epochs first, then thirty beside them.
        short = ("--method", "ewc", *forward, "--set", "train.epochs=2")
        records, stop = train(*short, "--phases", "1")
        assert stop is None, stop
        low = records[0]["wrote"]
        assert low.name == "model_weights_epoch_2.pth", low
        records, stop = train("--method", "ewc", *forward, "--phases", "1")
        assert stop is None, f"a file of a lower epoch count is no obstacle: {stop}"
        high = records[0]["wrote"]
        assert high == low.with_name("model_weights_epoch_30.pth"), high
        # The start of phase 2 is the file of the epoch count the configuration names.
        resumed, stop = train(*short, "--phases", "2")
        assert stop is None and resumed[0]["start"] == str(low), (stop, resumed)
        resumed, stop = train("--method", "ewc", *forward, "--phases", "2")
        assert stop is None and resumed[0]["start"] == str(high), (stop, resumed)
        # A count that no file of the phase before has: the stop names what is there.
        second = low.parent.parent / "phase_2"
        raises(
            FileNotFoundError,
            lambda: train("--method", "ewc", *forward, "--phases", "3", "--set", "train.epochs=5"),
            f"phase 3 continues phase 2 of this run, whose checkpoint is not there: "
            f"{second / 'model_weights_epoch_5.pth'}",
            f"{second} holds model_weights_epoch_2.pth, model_weights_epoch_30.pth",
            "set train.epochs",
            "--start-checkpoint <path>",
        )

        # The readers take the highest epoch file of the folder, or the file that is named.
        cfg = load(REGISTRY, env={})
        entry = runner.registry_entry(cfg, "ewc", "forward")
        assert runner.resolve_checkpoint(entry, 1) == high
        source = {
            "filename": "model_weights_epoch_30.pth",
            "un": {"root": "nowhere"},
            "reg": {"root": str(high.parent.parent)},
        }
        for filename, read in (
            ("model_weights_epoch_30.pth", high),
            (None, high),
            ("model_weights_epoch_2.pth", low),
        ):
            assert fit.endpoint_path({**source, "filename": filename}, "reg", 1) == read


def test_start_of_a_resumed_run():
    """A declared bootstrap starts phase 1 and no other phase, so a resumed run continues the
    phase before it; --start-checkpoint names any other start of a task phase."""
    forward = ("--class-order", "forward")
    with repository_stand_in() as scratch:
        train("--method", "bootstrap", *forward)
        records, _ = train("--method", "normal", *forward, "--phases", "1,2,3")
        elsewhere = scratch / "elsewhere.pth"
        elsewhere.touch()
        declared = (
            "--config",
            str(REGISTRY),
            "--set",
            f"checkpoints.bootstrap.forward={elsewhere}",
        )
        resumed, stop = train("--method", "normal", *forward, "--phases", "4", *declared)
        assert stop is None and resumed[0]["start"] == str(records[2]["wrote"]), (stop, resumed)
        first, stop = train("--method", "ewc", *forward, "--phases", "1", *declared)
        assert stop is None and first[0]["start"] == str(elsewhere), (stop, first)
        # At phase 1 a named start takes the place of the bootstrap, which exists here.
        named, stop = train(
            "--method", "lwf", *forward, "--phases", "1", "--start-checkpoint", str(elsewhere)
        )
        assert stop is None and named[0]["start"] == str(elsewhere), (stop, named)
        named, stop = train(
            "--method", "ewc", *forward, "--phases", "4,5", "--start-checkpoint", str(elsewhere)
        )
        assert stop is None and named[0]["start"] == str(elsewhere), (stop, named)
        assert named[1]["start"] == str(named[0]["wrote"])
        raises(
            FileNotFoundError,
            lambda: train(
                "--method", "ewc", *forward, "--phases", "6", "--start-checkpoint", "nowhere.pth"
            ),
            "the file that --start-checkpoint names is not there: nowhere.pth",
        )
        records, stop = train(
            "--method",
            "bootstrap",
            "--class-order",
            "reverse",
            "--start-checkpoint",
            str(elsewhere),
        )
        assert not records and "--start-checkpoint names the start of a task phase" in str(stop)


def test_chain_at_other_epochs():
    """The README chain with every run trained for two epochs: the bootstrap, the
    trajectories and the evaluation follow the epoch count by themselves, and the fit with
    fusion.source.filename: null."""
    rows = trace(
        train_args=("--set", "train.epochs=2"),
        fit_args=("--set", "fusion.source.filename=null"),
        paper_pins=False,
    )
    broken = [row for row in rows if not row[-1]]
    assert not broken, broken
    assert all(
        row[2].name in ("model_weights_epoch_2.pth", "learnable_wiseft_model.pth") for row in rows
    ), "every run wrote the two-epoch file"


if __name__ == "__main__":
    test_phase_checkpoint()
    test_fit_endpoints_of_ones_own()
    test_registry_of_ones_own()
    test_scripts_read_templates()
    test_pairing_follows_its_registry_entry()
    test_other_readers_check_before_they_read()
    test_stale_bootstrap_stops()
    test_bootstrap_guard()
    test_task_checkpoint_guard()
    test_two_epoch_counts_in_one_phase_folder()
    test_start_of_a_resumed_run()
    test_chain_at_other_epochs()
    print(
        "paths OK: a {phase} template, the highest epoch for a null filename and the "
        "trainer's bootstrap file at phase 0, a stop when no checkpoint is found, when an "
        "endpoint names no location and when a template names one file for two phases, the fit "
        "reading both and passing the expected count, a registry entry by template set on the "
        "runner's command line, the bootstrap read through the registry, endpoints and "
        "registry entries by template read by every experiment script, a pairing that would "
        "not follow its registry entry stopped, the same stops in the eight experiment "
        "scripts, the readers of coefficient files, the retrieval example, the soup and the "
        "held-out loss, a replaced bootstrap "
        "stopping while an older file could shadow it, the bootstrap guard, the guard of a "
        "task phase's checkpoint and its --overwrite, a higher epoch file stopping the run "
        "that would be hidden behind it, the next phase starting from the file of the "
        "configured epoch count, the readers taking the highest epoch file, a declared "
        "bootstrap starting phase 1 only and --start-checkpoint, the README chain "
        "at two epochs"
    )
