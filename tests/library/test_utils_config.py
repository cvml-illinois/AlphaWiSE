"""The bootstrap lookup, the seeding, the checkpoint blob and the layers of the configuration: their
order, unknown keys, includes, a number written without a dot or without a signed exponent, and
the line on a key that an include or the trainer's method file takes back from the caller's file,
and the one help that every --set carries.

    python tests/library/test_utils_config.py      (or: python -m pytest tests)
"""

import ast
import contextlib
import datetime
import importlib
import io
import itertools
import os
import pickle
import random
import shlex
import subprocess
import sys
import tempfile
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import yaml  # noqa: E402

import alphawise.train.__main__ as trainer  # noqa: E402
from alphawise.config import (  # noqa: E402
    Config,
    ConfigError,
    ConfigStop,
    load,
    overrides_from_cli,
    read_yaml,
)
from alphawise.continual_clip.config import load_flat_config, parse_overrides  # noqa: E402
from alphawise.continual_clip.model import _load_raw_state_dict  # noqa: E402
from alphawise.naming import SET_HELP  # noqa: E402
from alphawise.utils.checkpoint import (  # noqa: E402
    load_blob,
    load_model_state,
    save_phase_checkpoint,
    strip_prefixes,
)
from alphawise.utils.checks import FileNotFoundStop, KeyStop  # noqa: E402
from alphawise.utils.dist import unwrap  # noqa: E402
from alphawise.utils.paths import asset, resolve_bootstrap  # noqa: E402
from alphawise.utils.seed import seed_everything, worker_init_fn  # noqa: E402
from support import (  # noqa: E402
    REPO,
    NoData,
    REGISTRY,
    load_module,
    patched,
    raises,
    repository_stand_in,
)


def test_bootstrap_lookup():
    with repository_stand_in() as scratch:
        cfg = load(env={})
        assert resolve_bootstrap(cfg, "forward") is None
        phase_0 = scratch / "checkpoints/bootstrap/forward/phase_0"
        phase_0.mkdir(parents=True)
        (phase_0 / "model_weights_epoch_3.pth").touch()
        assert resolve_bootstrap(cfg, "forward").name == "model_weights_epoch_3.pth"
        assert resolve_bootstrap(cfg, "reverse") is None, "each class order has its own bootstrap"
        (phase_0 / "model_weights.pth").touch()
        assert resolve_bootstrap(cfg, "forward").name == "model_weights.pth", "the plain file wins"
        declared = load(
            REGISTRY,
            env={},
            cli_overrides={"checkpoints.bootstrap.forward": str(scratch / "nowhere.pth")},
        )
        raises(
            FileNotFoundError,
            lambda: resolve_bootstrap(declared, "forward"),
            "declares the shared phase-0 bootstrap",
            "nowhere.pth",
        )
    raises(
        FileNotFoundError, lambda: asset("no_such_asset.pt"), "no_such_asset.pt", "fetch_assets.py"
    )
    # A folder in the place of an asset is no asset.
    with repository_stand_in() as scratch:
        os.environ["ALPHAWISE_ASSETS"] = str(scratch)
        (scratch / "ViT_CLIP.pt").mkdir()
        raises(FileNotFoundStop, lambda: asset("ViT_CLIP.pt"), "missing asset 'ViT_CLIP.pt' at")


def draws():
    return random.random(), float(np.random.rand()), float(torch.rand(()))


def test_seeding():
    assert seed_everything(7) == 7
    first = draws()
    seed_everything(7)
    assert draws() == first, "random, numpy and torch restart together"
    assert seed_everything(None) is None and worker_init_fn(None) is None
    worker_init_fn(5)(2)
    assert draws() == first, "worker 2 of seed 5 draws as seed 7"
    worker_init_fn(5)(3)
    assert draws() != first, "workers draw different streams"


def test_checkpoint_blob():
    model = nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9)
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "checkpoint.pth"
        save_phase_checkpoint(
            model,
            optimizer,
            scheduler,
            path,
            epoch=3,
            avg_loss=0.5,
            extras={"extra": torch.ones(1)},
        )
        blob = load_blob(path)
        assert set(blob) == {
            "epoch",
            "model_state_dict",
            "optimizer_state_dict",
            "scheduler_state_dict",
            "avg_epoch_loss",
            "extra",
        }
        other = nn.Linear(2, 2)
        assert load_model_state(other, path)["epoch"] == 3
        assert all(
            torch.equal(value, other.state_dict()[name])
            for name, value in model.state_dict().items()
        )

        torch.save({"model_state_dict": {"weight": model.weight.detach()}}, path)
        raises(RuntimeError, lambda: load_model_state(nn.Linear(2, 2), path), "Missing key")
        load_model_state(nn.Linear(2, 2), path, strict=False)

        # Only tensors and Python primitives load: a blob that holds another object is refused.
        torch.save({"model_state_dict": model.state_dict(), "note": Path("x")}, path)
        raises(pickle.UnpicklingError, lambda: load_blob(path), "Weights only load failed")

        # A command that runs before the one that writes its checkpoint ends with one message.
        for absent in (Path(scratch) / "typo.pth", Path(scratch)):  # a folder is no file
            raises(
                FileNotFoundStop,
                lambda: load_blob(absent),
                f"the checkpoint is not there: {absent}. Run the command that writes it first",
            )

    # A prefix is one that every key carries; one that only some carry is a name of the model.
    assert strip_prefixes({"module.a": 1, "module.b": 2}) == {"a": 1, "b": 2}
    assert strip_prefixes({"base.w": 1, "base.v": 2}) == {"w": 1, "v": 2}
    assert strip_prefixes({"module.base.w": 1, "module.base.v": 2}) == {"base.w": 1, "base.v": 2}
    for own_names in ({"base.w": 1, "visual.w": 2}, {"module.w": 1, "base.v": 2, "plain": 3}, {}):
        assert strip_prefixes(own_names) == own_names

    class Wrapper:
        module = model

    assert unwrap(Wrapper()) is model and unwrap(model) is model


def test_every_loader_reads_the_same_checkpoint_forms():
    """The loader of the trainers and the CLIP loader read the same forms of a checkpoint. Both
    read a bare state dict, the entry that this package writes, and the entry that other code
    writes, with or without the prefix of a wrapper. In a file that holds both entries, they read
    the one that this package writes."""
    model = nn.Linear(2, 1)
    state = model.state_dict()
    forms = {
        "bare": lambda weights: weights,
        "model_state_dict": lambda weights: {"epoch": 3, "model_state_dict": weights},
        "state_dict": lambda weights: {"epoch": 3, "state_dict": weights},
        "both": lambda weights: {
            "state_dict": {name: value + 1 for name, value in weights.items()},
            "model_state_dict": weights,
        },
    }
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "checkpoint.pth"
        for (form, wrap), prefix in itertools.product(forms.items(), ("", "module.", "base.")):
            torch.save(wrap({prefix + name: value for name, value in state.items()}), path)
            other = nn.Linear(2, 1)
            load_model_state(other, path)
            for loader, read in (
                ("the trainers", other.state_dict()),
                ("CLIP", _load_raw_state_dict(path)),
            ):
                assert read.keys() == state.keys(), (form, prefix, loader)
                assert all(torch.equal(read[name], state[name]) for name in state), (form, loader)


def test_version_is_that_of_the_installed_package():
    """alphawise.__version__ is the version pip installed, and a checkout that was never
    installed says that it is unknown. The package file is read from a folder of its own, away
    from any installed copy."""
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        (folder / "alphawise").mkdir()
        (folder / "alphawise" / "__init__.py").write_text(
            (REPO / "alphawise" / "__init__.py").read_text()
        )

        def version() -> str:
            show = [sys.executable, "-S", "-c", "import alphawise; print(alphawise.__version__)"]
            env = {**os.environ, "PYTHONPATH": scratch}
            run = subprocess.run(show, cwd=scratch, env=env, capture_output=True, text=True)
            assert run.returncode == 0, run.stderr
            return run.stdout.strip()

        assert version() == "unknown"
        installed = folder / "alphawise-7.8.9.dist-info"
        installed.mkdir()
        (installed / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: alphawise\nVersion: 7.8.9\n"
        )
        assert version() == "7.8.9"


def test_configuration_layers():
    with tempfile.TemporaryDirectory() as scratch, repository_stand_in() as cwd:
        scratch = Path(scratch)
        site = scratch / "site.yaml"
        site.write_text("train: {epochs: 11}\n")
        assert load(env={})["train.epochs"] == 30
        assert load(env={"ALPHAWISE_CONFIG": str(site)})["train.epochs"] == 11
        (scratch / "other_site.yaml").write_text("train: {epochs: 12}\n")
        both = os.pathsep.join([str(site), str(scratch / "other_site.yaml")])
        assert load(env={"ALPHAWISE_CONFIG": both})["train.epochs"] == 12, "the last file wins"
        assert (
            load(env={"ALPHAWISE_CONFIG": str(site), "ALPHAWISE__TRAIN__EPOCHS": "12"})[
                "train.epochs"
            ]
            == 12
        )
        assert (
            load(env={"ALPHAWISE__TRAIN__EPOCHS": "12"}, cli_overrides={"train.epochs": 13})[
                "train.epochs"
            ]
            == 13
        ), "--set wins over the environment"
        assert load(env={"ALPHAWISE_DATA_ROOT": "/d"})["data.train.img_root"] == "/d/train/img"

        message = raises(
            ConfigError,
            lambda: load(env={}, cli_overrides={"train.epoch": 5}),
            "unknown config key 'train.epoch'",
        )
        assert message.endswith("Use one of them."), message
        raises(
            ConfigError, lambda: load(env={}, cli_overrides={"trian.epochs": 5}), "is not a section"
        )
        message = raises(
            ConfigError, lambda: load(env={"ALPHAWISE__TRAIN__EPOCH": "5"}), "unknown config key"
        )
        assert message.endswith("Use one of them."), message
        raises(
            ConfigError, lambda: overrides_from_cli(["train.epochs"]), "expected dotted.key=value"
        )
        assert overrides_from_cli(["a.b=1.0e-3", "c=[1, 2]", "d=null", "e=text", "f=g=h"]) == {
            "a.b": 1.0e-3,
            "c": [1, 2],
            "d": None,
            "e": "text",
            "f": "g=h",
        }

        # An include is read beside the file that names it, never from the working directory.
        (scratch / "part.yaml").write_text("train: {epochs: 5}\n")
        (scratch / "whole.yaml").write_text("includes: [part.yaml]\n")
        (cwd / "part.yaml").write_text("train: {epochs: 99}\n")
        assert load(scratch / "whole.yaml", env={})["train.epochs"] == 5

        # Two files that include each other are each read once.
        (scratch / "a.yaml").write_text("includes: [b.yaml]\ntrain: {epochs: 6}\n")
        (scratch / "b.yaml").write_text("includes: [a.yaml]\ntrain: {batch_size: 8}\n")
        cycle = load(scratch / "a.yaml", env={})
        assert (cycle["train.epochs"], cycle["train.batch_size"]) == (6, 8)

        (scratch / "needs.yaml").write_text('paths: {data_root: "${env:REQUIRED_ROOT}"}\n')
        raises(
            ConfigError, lambda: load(scratch / "needs.yaml", env={}), "REQUIRED_ROOT is required"
        )
        assert load(scratch / "needs.yaml", env={"REQUIRED_ROOT": "/x"})["paths.data_root"] == "/x"
        (scratch / "root.yaml").write_text('paths: {data_root: "${repo_root}/data"}\n')
        assert load(scratch / "root.yaml", env={})["paths.data_root"] == f"{REPO}/data"

        # A document marked __open__ takes sections that no file declares.
        (scratch / "open.yaml").write_text("__open__: true\n")
        assert load(scratch / "open.yaml", env={}, cli_overrides={"new.key": 1})["new.key"] == 1

        # The resolved document is handed out as a copy and dumped in its declared order.
        resolved = load(env={})
        document = resolved.to_dict()
        document["train"]["epochs"] = 0
        assert resolved["train.epochs"] == 30, "a change of the copy leaves the document as it was"
        assert list(document) != sorted(document), "the declared order is not the sorted one"
        resolved.dump(scratch / "resolved.yaml")
        dumped = read_yaml((scratch / "resolved.yaml").read_text())
        assert dumped == resolved.to_dict() and list(dumped) == list(document)

        # ALPHAWISE_CONFIG_DIR names the folder that the shipped configs are read from.
        (scratch / "shipped").mkdir()
        (scratch / "shipped" / "base.yaml").write_text("train: {epochs: 3}\n")
        os.environ["ALPHAWISE_CONFIG_DIR"] = str(scratch / "shipped")
        try:
            assert load(env={})["train.epochs"] == 3
            # A stop for an unknown key lists the keys of the section that was reached.
            (scratch / "shipped" / "base.yaml").write_text("a: 1\nb: {c: 1, d: {e: 1, f: 1}}\n")
            for start, listed in (("", "the top level are a, b"), ("b.d.", "b.d are e, f")):
                for end, what, remedy in (
                    ("x", "", "Use one of them."),
                    ("x.y", ": 'x' is not a section", "Start the key with one of them."),
                ):
                    key = start + end
                    message = stop_message(lambda: load(env={}, cli_overrides={key: 1}))
                    stop = f"unknown config key {key!r}{what}. The keys under {listed}. {remedy}"
                    assert message == stop, message
            (scratch / "shipped" / "base.yaml").write_text('a: "x${a}"\n')
            assert stop_message(lambda: load(env={})) == (
                "interpolation did not settle; check for a cycle in ${...} references"
            )
        finally:
            del os.environ["ALPHAWISE_CONFIG_DIR"]


def test_numbers_without_a_dot_or_a_signed_exponent():
    """YAML 1.1 leaves 1e-4 and 1.0e4 as text; every layer reads them as numbers."""
    numbers = {
        "1e-4": 1e-4,
        "1e4": 1e4,
        "1.0e4": 1e4,
        "5E-5": 5e-5,
        "-2e+3": -2e3,
        ".5e-2": 0.005,
        "1.0e-3": 1e-3,
        "1.0e+4": 1e4,
    }
    key = "train.optimizer.lr"
    for text, value in numbers.items():
        for cfg in (
            load(env={}, cli_overrides=overrides_from_cli([f"{key}={text}"])),
            load(env={"ALPHAWISE__TRAIN__OPTIMIZER__LR": text}),
        ):
            assert cfg[key] == value and type(cfg[key]) is float, (text, cfg[key])
    with tempfile.TemporaryDirectory() as scratch:
        overlay = Path(scratch) / "rates.yaml"
        overlay.write_text(
            "train:\n  optimizer: {lr: 1e-4, weight_decay: 1E-1}\n  scheduler: {gamma: '9e-1'}\n"
        )
        cfg = load(overlay, env={})
        assert (cfg[key], cfg["train.optimizer.weight_decay"]) == (1e-4, 0.1)
        assert cfg["train.scheduler.gamma"] == "9e-1", "a quoted value stays text"
        overlay.write_text('paths: {data_root: "${env:RATE:-2e-3}"}\n')
        assert load(overlay, env={})["paths.data_root"] == 2e-3
        assert load(overlay, env={"RATE": "3e-3"})["paths.data_root"] == 3e-3
    # A setting of EWC in the same form, an exponent without a sign.
    clamp = load(
        "method/ewc.yaml",
        env={},
        cli_overrides=overrides_from_cli(["method.ewc.fisher_clamp_max=1e4"]),
    )["method.ewc.fisher_clamp_max"]
    assert clamp == 10000.0 and type(clamp) is float
    # What is no number stays what it was.
    for text, value in (
        ("30", 30),
        ("text", "text"),
        ("1e", "1e"),
        ("e5", "e5"),
        ("1e5x", "1e5x"),
        ("0x1e3", 0x1E3),
        ("null", None),
        ("[1e-4]", [1e-4]),
    ):
        assert read_yaml(text) == value and type(read_yaml(text)) is type(value), text


def printed_by(call) -> tuple:
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        result = call()
    return result, printed.getvalue().splitlines()


def test_keys_an_include_takes_back_are_reported():
    """The loading order stays: a later file wins, with the files it includes. When an include
    takes back a key that the caller's earlier file set, one line per key says so."""
    with tempfile.TemporaryDirectory() as scratch, repository_stand_in():
        mine = Path(scratch) / "mine.yaml"
        mine.write_text("fusion:\n  fit: {batch_size: 32, epochs: 10}\n  data: {seed: 7}\n")
        keys = ("fusion.fit.batch_size", "fusion.fit.epochs", "fusion.data.seed")
        pairing = "fusion/normal_ewc.yaml"
        cfg, lines = printed_by(lambda: load(mine, pairing, env={}))
        assert tuple(cfg[key] for key in keys) == (64, 150, 42), "the include still wins"
        assert lines == [
            f"note: {key} is {final}, not the {wanted} of {mine}: {pairing} is read after it and "
            f"a file it includes sets the key again. To keep the value, pass --set {key}={wanted}, "
            f"or give {mine} after {pairing}."
            for key, final, wanted in zip(keys, (64, 150, 42), (32, 10, 7))
        ], lines
        # Once per process: a command may resolve its configuration again.
        assert printed_by(lambda: load(mine, pairing, env={}))[1] == []
        # The caller's file last keeps its values, and nothing is said.
        cfg, lines = printed_by(lambda: load(pairing, mine, env={}))
        assert tuple(cfg[key] for key in keys) == (32, 10, 7) and lines == []

        # A layer that restores the value leaves nothing to report for its key.
        other = Path(scratch) / "other.yaml"
        other.write_text("fusion:\n  fit: {batch_size: 32, epochs: 10}\n")
        cfg, lines = printed_by(
            lambda: load(other, pairing, env={}, cli_overrides={"fusion.fit.batch_size": 32})
        )
        assert cfg["fusion.fit.batch_size"] == 32 and len(lines) == 1, lines
        assert lines[0].startswith("note: fusion.fit.epochs is 150, not the 10 of "), lines
        # A later file that sets the key in its own text wins as the order says: no line.
        later = Path(scratch) / "later.yaml"
        later.write_text(f"includes: [{pairing}]\nfusion:\n  fit: {{batch_size: 16, epochs: 5}}\n")
        cfg, lines = printed_by(lambda: load(other, later, env={}))
        assert (cfg["fusion.fit.batch_size"], cfg["fusion.fit.epochs"]) == (16, 5) and lines == []
        # So does a third file that states the value an include had already put back.
        third, same = Path(scratch) / "third.yaml", Path(scratch) / "same.yaml"
        third.write_text("fusion:\n  fit: {batch_size: 32}\n")
        same.write_text("fusion:\n  fit: {batch_size: 64}\n")
        cfg, lines = printed_by(lambda: load(third, pairing, same, env={}))
        assert cfg["fusion.fit.batch_size"] == 64 and lines == [], lines
        # An include that replaces a whole section takes back the keys below it.
        flat = Path(scratch) / "flat.yaml"
        (Path(scratch) / "part.yaml").write_text("train: {dataloader: null}\n")
        flat.write_text("includes: [part.yaml]\n")
        workers = Path(scratch) / "workers.yaml"
        workers.write_text("train: {dataloader: {num_workers: 2}}\n")
        cfg, lines = printed_by(lambda: load(workers, flat, env={}))
        assert cfg["train.dataloader"] is None and len(lines) == 1, lines
        assert lines[0].startswith(
            f"note: train.dataloader.num_workers is <absent>, not the 2 of {workers}"
        ), lines
        # A later file whose own text replaces the section decides the keys below it.
        replacing = Path(scratch) / "replacing.yaml"
        replacing.write_text("train: {dataloader: null}\n")
        cfg, lines = printed_by(lambda: load(workers, replacing, env={}))
        assert cfg["train.dataloader"] is None and lines == [], lines
        # An include that sets the value a key already had takes nothing back, whatever --set does.
        held, inner, outer = (Path(scratch) / f"{name}.yaml" for name in ("held", "inner", "outer"))
        held.write_text("fusion:\n  fit: {batch_size: 32}\n")
        inner.write_text("fusion:\n  fit: {batch_size: 32}\n")
        outer.write_text("includes: [inner.yaml]\n")
        cfg, lines = printed_by(
            lambda: load(held, outer, env={}, cli_overrides={"fusion.fit.batch_size": 7})
        )
        assert cfg["fusion.fit.batch_size"] == 7 and lines == [], lines
        # Only rank 0 reports: the other ranks of a distributed run resolve the same files.
        ranked = Path(scratch) / "ranked.yaml"
        ranked.write_text("fusion:\n  fit: {batch_size: 32}\n")
        assert printed_by(lambda: load(ranked, pairing, env={"RANK": "1"}))[1] == []
        assert len(printed_by(lambda: load(ranked, pairing, env={"RANK": "0"}))[1]) == 1
        # What an earlier file asked for is shown as it resolves: a reference to the document, one
        # to the environment, and one that cannot resolve as written.
        refer = Path(scratch) / "refer.yaml"
        refer.write_text(
            'fusion:\n  fit: {batch_size: "${fusion.fit.epochs}", epochs: "${env:WIDTH:-10}"}\n'
            '  data: {seed: "${env:NEEDED}"}\n'
        )
        cfg, lines = printed_by(lambda: load(refer, pairing, env={"WIDTH": "48"}))
        assert len(lines) == 3 and all(
            line.startswith(prefix)
            for line, prefix in zip(
                lines,
                (
                    f"note: fusion.fit.batch_size is 64, not the 150 of {refer}: ",
                    f"note: fusion.fit.epochs is 150, not the 48 of {refer}: ",
                    f"note: fusion.data.seed is 42, not the ${{env:NEEDED}} of {refer}: ",
                ),
            )
        ), lines
        # A log file holds the line as soon as it is printed, and not only once the run has ended.
        logged = Path(scratch) / "logged.yaml"
        logged.write_text("fusion:\n  data: {seed: 7}\n")
        log = io.TextIOWrapper(io.BytesIO())
        with contextlib.redirect_stdout(log):
            load(logged, pairing, env={})
        assert b"note: fusion.data.seed is 42" in log.buffer.getvalue()


def test_method_file_of_the_trainer_is_reported():
    """The trainer reads the file of --method after every --config. A key of the caller's
    file that it sets again is reported like one that an include took back."""
    with tempfile.TemporaryDirectory() as scratch, repository_stand_in():

        def corpus_of_mine(name: str) -> Path:
            """A file of the caller's own; each name gives lines that were not printed yet."""
            path = Path(scratch) / name
            path.write_text(
                "data: {train_clips: null}\ncontinual: {memory: {balancing: true}}\n"
                "train: {epochs: 3}\n"
            )
            return path

        def expected(mine: Path) -> list:
            return [
                f"note: {key} is {final}, not the {wanted} of {mine}: method/icarl.yaml is read "
                f"after it and sets the key again. To keep the value, pass --set {key}={wanted}."
                for key, final, wanted in (
                    ("data.train_clips", "splits/train_clips_icarl_der_cclip.txt", "null"),
                    ("continual.memory.balancing", "false", "true"),
                )
            ]

        first = corpus_of_mine("first.yaml")
        cfg, lines = printed_by(lambda: load(first, "method/icarl.yaml", env={}, appended=1))
        assert lines == expected(first) and cfg["train.epochs"] == 3, lines
        # Two files that the caller named in this order are the caller's choice.
        second = corpus_of_mine("second.yaml")
        assert printed_by(lambda: load(second, "method/icarl.yaml", env={}))[1] == []

        # Through the command: the same lines, and none while --set restores the values.
        def trained(mine: Path, *flags) -> list:
            stand_ins = {
                "run_phase": lambda *a, **k: {"checkpoint": "written"},
                "build_audioclip": lambda *a, **k: None,
                "phase_loader": lambda *a, **k: (NoData(), None, None),
            }
            printed = io.StringIO()
            with patched(trainer, **stand_ins), contextlib.redirect_stdout(printed):
                trainer.main(
                    [
                        "--config",
                        str(mine),
                        "--method",
                        "icarl",
                        "--class-order",
                        "forward",
                        "--phases",
                        "1",
                        "--from-backbone",
                        *flags,
                    ]
                )
            return [line for line in printed.getvalue().splitlines() if line.startswith("note:")]

        assert trained(second) == expected(second)
        # A file of ALPHAWISE_CONFIG is the operator's own and wins without a word.
        site = Path(scratch) / "site.yaml"
        site.write_text("train: {epochs: 4}\n")
        cfg, lines = printed_by(
            lambda: load(
                corpus_of_mine("fourth.yaml"),
                "method/normal.yaml",
                env={"ALPHAWISE_CONFIG": str(site)},
                appended=1,
            )
        )
        assert cfg["train.epochs"] == 4 and lines == [], lines
        third = corpus_of_mine("third.yaml")
        assert (
            trained(
                third, "--set", "data.train_clips=null", "--set", "continual.memory.balancing=true"
            )
            == []
        )
        assert trained(third) == expected(third)


def test_every_option_of_a_public_command_has_a_help_text():
    """Every option of the commands in alphawise, experiments/paper, and scripts has a help text,
    so this test fails when an option is added without one."""
    without, count = [], 0
    for folder in ("alphawise", "experiments/paper", "scripts"):
        for path in sorted((REPO / folder).rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument":
                    count += 1
                    if "help" not in [word.arg for word in node.keywords]:
                        without.append(f"{path.relative_to(REPO)}:{node.lineno}")
    assert count and not without, without


def imported_on_a_base_install(load, source):
    """Return ``load(source)``, a command module, even when matplotlib is not installed.

    A figure renderer imports matplotlib at its top, and matplotlib comes with the ``analysis``
    extra, not with ``pip install -e .``. Printing the renderer's help text draws nothing, so each
    module of matplotlib that is not found gets a stand-in and the import runs again. Every module
    that such a run imported is then forgotten, so that no later import finds a stand-in or a module
    that imported one.
    """
    stand_ins: dict[str, unittest.mock.MagicMock] = {}
    while True:
        known, standing_in = set(sys.modules), bool(stand_ins)
        sys.modules.update(stand_ins)
        try:
            return load(source)
        except ModuleNotFoundError as error:
            missing = error.name or ""
            if missing.split(".")[0] != "matplotlib" or missing in stand_ins:
                raise
            stand_ins[missing] = unittest.mock.MagicMock()
        finally:
            for name in set(sys.modules) - known if standing_in else ():
                parent, _, child = name.rpartition(".")
                if getattr(sys.modules.get(parent), child, None) is sys.modules[name]:
                    delattr(sys.modules[parent], child)
                del sys.modules[name]


def test_every_set_option_carries_the_one_help():
    """Each command of the repository that takes --set describes it with naming.SET_HELP, and
    the help it prints holds that text, so a command added later with a bare --set fails here."""
    assert "repeatable" in SET_HELP and "config file" in SET_HELP, SET_HELP
    commands = []
    sources = [*(REPO / "alphawise").rglob("*.py"), *(REPO / "experiments").rglob("*.py")]
    for path in sorted(sources):
        for node in ast.walk(ast.parse(path.read_text())):
            if (
                isinstance(node, ast.Call)
                and getattr(node.func, "attr", "") == "add_argument"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == "--set"
            ):
                described = [word for word in node.keywords if word.arg == "help"]
                named = getattr(described[0].value, "id", "") if len(described) == 1 else None
                assert named == "SET_HELP", (
                    f"{path.relative_to(REPO)}:{node.lineno} describes --set by something other "
                    f"than naming.SET_HELP"
                )
                commands.append(path)
    assert commands, "no command takes --set"
    for path in commands:
        relative = path.relative_to(REPO)
        if relative.parts[0] == "alphawise":
            name = ".".join(relative.with_suffix("").parts)
            module = imported_on_a_base_install(importlib.import_module, name)
        else:
            module = imported_on_a_base_install(load_module, path)
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed), contextlib.suppress(SystemExit):
            module.main(["--help"])
        assert " ".join(SET_HELP.split()) in " ".join(printed.getvalue().split()), relative


# The marks of YAML, white space, and the characters that special plain scalars are built from.
YAML_CHARACTERS = "[]{}:,-?!&*#|>'\"%@`~.=<\\" + " \t\n" + "a10ex_+no"
# Texts that YAML reads as something other than the text.
SPECIAL_TEXTS = (
    *("1e-4", "1.0e4", "-.5e3", "true", "no", "null", "~", "", "2026-12-19"),
    *("1:30", "0x1F", "010", " a", "a ", "a: b", "- a", "#x", "a #b", "a\nb"),
    *("[1, 2]", "{a: 1}", ".inf", "..."),
)
INVALID_TEXTS = ("2026-02-30", "*", "!!timestamp a")
ORDINARY_TEXTS = (
    *("it's", 'say "hi"', "caf\u00e9", "\u6570\u636e", "plain", "a/b.txt", "$HOME"),
    "a b" * 40,
)
TEXTS = (*SPECIAL_TEXTS, *INVALID_TEXTS, *ORDINARY_TEXTS, "a\u2028b")
OTHER_VALUES = (
    *(None, True, False, 0, -3, 32, 1.5, 1e-4, 1e-10, 1e20, float("inf")),
    *(datetime.date(2026, 12, 19), [1, 2], [1e-4, "a"], ["1e-4", "true", ""], [], {}),
    list(range(60)),
)


def short_texts(longest: int) -> list:
    return [
        "".join(characters)
        for length in range(longest + 1)
        for characters in itertools.product(YAML_CHARACTERS, repeat=length)
    ]


def stop_message(call) -> str:
    try:
        call()
    except (ConfigStop, KeyStop) as stop:
        return stop.args[0]
    return ""


def framed(message: str, *frames) -> bool:
    one_line = message.splitlines() == [message]
    return one_line and any(message.startswith(s) and message.endswith(e) for s, e in frames)


def test_text_that_is_not_valid_yaml_stops_with_its_source():
    """A slip in a ``--set`` value, a config file, or an environment value ends in one message
    that names the text and says what to do, in the main pipeline and in the class-incremental
    drivers."""
    quoting = (
        ". Write the value as it would stand in a config file. To pass a text value in quotes, "
        "quote the whole argument for the shell, as in --set 'key=\"text\"'."
    )
    # Every text of up to three characters over the characters that carry meaning in YAML.
    for text in (*short_texts(3), *TEXTS):
        # The message of PyYAML itself changes with its version, so only the source and the remedy
        # are asserted.
        frame = (f"the value of --set k, {text!r}, is not valid YAML: ", quoting)
        for parse in (overrides_from_cli, parse_overrides):
            message = stop_message(lambda: parse([f"k={text}"]))
            assert not message or framed(message, frame), message
            assert message or text not in INVALID_TEXTS, text

    # The message holds what PyYAML found and, when PyYAML names the place, the line and the column
    # counted from 1. PyYAML names no place for a date that does not exist.
    for text, place in (("a: 1\nb: @x", " at line 2, column 4"), ("2026-02-30", "")):
        try:
            yaml.safe_load(text)
        except (yaml.MarkedYAMLError, ValueError) as error:
            problem = getattr(error, "problem", error)
        message = stop_message(lambda: read_yaml(text))
        assert message == f"the text is not valid YAML: {problem}{place}. Correct it.", message
    # The message holds PyYAML's whole sentence about a second document.
    message = stop_message(lambda: read_yaml("a: 1\n---\nb: 2"))
    assert framed(
        message,
        ("the text is not valid YAML: expected ", " document at line 2, column 1. Correct it."),
    ), message

    with tempfile.TemporaryDirectory() as scratch, repository_stand_in():
        os.environ["ALPHAWISE_CONFIG_DIR"] = scratch
        (Path(scratch) / "base.yaml").write_text("run: {tag: base}\n")
        file = Path(scratch).resolve() / "mine.yaml"
        invalid = (f"the config file {file} is not valid YAML: ", "Correct the file at that place.")
        no_mapping = (f"the config file {file} holds no mapping ", "every setting as key: value.")
        no_names = (f"the includes entry of the config file {file} is ", "second.yaml].")
        no_key = (f"{file}: unknown keys ", "Use one of them.")

        def pipeline():
            return load(file, env={}).to_dict()

        def benchmarks():
            return load_flat_config({"a": 1}, file)

        odd_keys = ("run: 5", "run: [1]", "5: 1", "run: {5: 1}", "? [a]\n: 1")
        for text in (*short_texts(2), *TEXTS, *odd_keys):
            file.write_text(text, encoding="utf-8")
            message = stop_message(pipeline)
            assert not message or framed(message, invalid, no_mapping), (text, message)
            message = stop_message(benchmarks)
            assert not message or framed(message, invalid, no_mapping, no_key), (text, message)
        for content, frame in (
            (b"run: {tag: [1", invalid),
            (b"run: {tag: 2026-02-30}", invalid),
            ("run: {tag: caf\u00e9}".encode("latin-1"), invalid),
            (b"- a", no_mapping),
            (b"a", no_mapping),
            (b"[]", no_mapping),
            (b"0", no_mapping),
        ):
            file.write_bytes(content)
            assert framed(stop_message(pipeline), frame), content
            assert framed(stop_message(benchmarks), frame), content
        for names in ("5", "a", "[5]", "{a: 1}", "true"):
            file.write_text(f"includes: {names}")
            message = stop_message(pipeline)
            assert framed(message, no_names) and f" is {names}, not a list " in message, message
            assert framed(stop_message(benchmarks), no_key), names
        for key in ("5", "null", "true", "2026-12-19", "1.5"):
            file.write_text(f"{key}: 1\nname: 2")
            assert framed(stop_message(benchmarks), no_key), key
            for dotted in ("nope", "nope.a"):
                message = stop_message(lambda: load(file, env={}, cli_overrides={dotted: 1}))
                assert framed(message, (f"unknown config key {dotted!r}", "one of them.")), key
        for text in ("", "#x"):
            file.write_text(text)
            assert (pipeline(), benchmarks()) == ({"run": {"tag": "base"}}, {"a": 1}), text
        file.write_text("includes:\nrun: {tag: mine}")
        assert pipeline() == {"run": {"tag": "mine"}}

        variable = "the value of the environment variable {}, '[1', is not valid YAML: "
        layer = stop_message(lambda: load(env={"ALPHAWISE__RUN__TAG": "[1"}))
        assert framed(layer, (variable.format("ALPHAWISE__RUN__TAG"), "Correct the variable."))
        file.write_text('run: {tag: "${env:T}"}')
        reference = stop_message(lambda: load(file, env={"T": "[1"}))
        assert framed(reference, (variable.format("T"), "Correct the variable."))
        file.write_text('run: {tag: "${env:T:-[1}"}')
        default = "the default of the reference ${env:T:-[1}, '[1', is not valid YAML: "
        remedy = "Correct it in the config file that holds the reference."
        assert framed(stop_message(pipeline), (default, remedy))


def test_dump_and_note_write_what_the_reader_returns():
    """What :meth:`Config.dump` writes, and what the note prints after ``--set key=``, is read
    back as the same value, also for a text that YAML would read as a number, a truth value, or
    nothing."""
    with tempfile.TemporaryDirectory() as scratch, repository_stand_in():
        scratch = Path(scratch)
        section, not_a_number = {"a": 1}, float("nan")
        # Every text of up to three characters over the characters that carry meaning in YAML.
        values = [*short_texts(3), *TEXTS, *OTHER_VALUES, section, not_a_number]
        Config({f"k{n}": value for n, value in enumerate(values)}).dump(scratch / "dumped.yaml")
        read = read_yaml((scratch / "dumped.yaml").read_text())
        assert list(read) == [f"k{n}" for n in range(len(values))]
        pairs = zip(values, read.values())
        changed = [(value, back) for value, back in pairs if repr(value) != repr(back)]
        assert not changed, changed[:10]

        os.environ["ALPHAWISE_CONFIG_DIR"] = str(scratch)
        (scratch / "base.yaml").write_text("run: {tag: base}\n")
        (scratch / "inner.yaml").write_text("run: {tag: taken}\n")
        (scratch / "later.yaml").write_text("includes: [inner.yaml]\n")
        # NaN is unequal to itself, so the note for it cannot end.
        for number, value in enumerate([*short_texts(2), *TEXTS, *OTHER_VALUES]):
            mine = scratch / f"{number}.yaml"
            Config({"run": {"tag": value}}).dump(mine)
            cfg, lines = printed_by(lambda: load(mine, "later.yaml", env={}))
            assert cfg["run.tag"] == "taken" and len(lines) == 1, (value, lines)
            # The note prints an ordinary text as it is, including any character outside ASCII.
            as_it_is = value not in ORDINARY_TEXTS or f", not the {value} of " in lines[0]
            assert as_it_is, (value, lines)
            command = lines[0].split("To keep the value, pass ", 1)[1].rsplit(", or give ", 1)[0]
            words = shlex.split(command)
            assert len(words) == 2 and words[0] == "--set", (value, command)
            assert words[1].startswith("run.tag="), (value, command)
            restored = overrides_from_cli(words[1:])
            cfg, lines = printed_by(
                lambda: load(mine, "later.yaml", env={}, cli_overrides=restored)
            )
            assert repr(cfg["run.tag"]) == repr(value) and lines == [], (value, command, lines)


if __name__ == "__main__":
    test_bootstrap_lookup()
    test_seeding()
    test_checkpoint_blob()
    test_every_loader_reads_the_same_checkpoint_forms()
    test_version_is_that_of_the_installed_package()
    test_configuration_layers()
    test_numbers_without_a_dot_or_a_signed_exponent()
    test_keys_an_include_takes_back_are_reported()
    test_method_file_of_the_trainer_is_reported()
    test_every_option_of_a_public_command_has_a_help_text()
    test_every_set_option_carries_the_one_help()
    test_text_that_is_not_valid_yaml_stops_with_its_source()
    test_dump_and_note_write_what_the_reader_returns()
    print(
        "utils and config OK: the bootstrap lookup, the seeding, the checkpoint blob, the same "
        "checkpoint forms for every loader, the version of the package, the layers "
        "of the configuration, 1e-4 and 1.0e4 read as numbers in every layer, a key that an "
        "include or the trainer's method file takes back reported in one line, every --set carries "
        "the one help, every option of a public command has a help text, "
        "a text that is not valid YAML stops with its source, and the dump and the "
        "note write what the reader returns as the same value"
    )
