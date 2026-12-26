"""The evaluation: the six retrieval metrics on a stub model against values worked out by hand,
the pieces of the runner and its command line, the five transfer measures on a matrix written
out here, the seeded subset draw, the class label of each encoded embedding, the loader of a
checkpoint (a load that differs from the backbone reported, a missing tensor a stop) and a phase
of the evaluation split without a sample.

    python tests/library/test_eval.py      (or: python -m pytest tests)
"""

import contextlib
import csv
import dataclasses
import io
import itertools
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import alphawise.eval.runner as runner  # noqa: E402
import alphawise.eval.transfer as transfer  # noqa: E402
from alphawise.data.audioset import CLASS_ORDERS, POOLS, Corpus  # noqa: E402
from alphawise.eval import encode, retrieval  # noqa: E402
from alphawise.eval.subset import EvalSubset, build_eval_subset  # noqa: E402
from alphawise.naming import metric_cols  # noqa: E402
from alphawise.utils.checks import FileExistsStop, RuntimeStop, ValueStop  # noqa: E402
from support import (  # noqa: E402
    CLIPS,
    class_corpus,
    corpus,
    patched,
    quiet,
    raises,
    repository_stand_in,
)


CLASSES = ["c0", "c1", "c2"]


class Stub(nn.Module):
    """An embedding is its input; the text of class i is the i-th unit vector."""

    def __init__(self):
        super().__init__()
        self.logit_scale = nn.Parameter(torch.zeros(()))
        self.logit_scale_at = nn.Parameter(torch.zeros(()))
        self.logit_scale_ai = nn.Parameter(torch.zeros(()))

    def forward(self, audio=None, image=None, text=None, batch_indices=None):
        text_features = None
        if text is not None:
            text_features = torch.stack([torch.eye(3)[CLASSES.index(names[0])] for names in text])
        return ((audio, image, text_features), (None, None, None)), None


class Phase:
    text_classes = CLASSES
    class_to_idx = {name: index for index, name in enumerate(CLASSES)}


#: (audio, image, labels). Audio ranks the classes c1 c0 c2, c1 c2 c0, c2 c0 c1 and c0 c2 c1; the
#: images rank them c0 c1 c2, c0 c1 c2, c1 c2 c0 and c0 c2 c1.
SAMPLES = [
    ([0.2, 0.9, 0.1], [0.9, 0.2, 0.1], ["c0"]),
    ([0.1, 0.9, 0.3], [0.9, 0.4, 0.1], ["c1"]),
    ([0.3, 0.1, 0.9], [0.2, 0.9, 0.3], ["c2"]),
    ([0.9, 0.1, 0.2], [0.8, 0.1, 0.3], ["c0", "c2"]),
]


def test_retrieval_metrics_by_hand():
    rows = [(torch.tensor(audio), torch.tensor(image), labels) for audio, image, labels in SAMPLES]
    loader = [[list(field) for field in zip(*rows[start : start + 2])] for start in (0, 2)]
    with contextlib.redirect_stderr(io.StringIO()):
        scores = retrieval.evaluate_phase(Stub(), loader, Phase(), torch.device("cpu"))
    expected = {
        # Audio to text: the first query misses (its label is second), the others hit.
        "a2t_r1": 3 / 4,
        "a2t_map": (1 / 2 + 1 + 1 + 1) / 4,
        # Image to text: the second and third queries rank their label second.
        "i2t_r1": 2 / 4,
        "i2t_map": (1 + 1 / 2 + 1 / 2 + 1) / 4,
        # Image to audio over the four clips, a clip being relevant when it shares a label:
        # ranks of the relevant clips 1 and 3; 3; 3 and 4; 1, 2 and 3.
        "i2a_r1": 2 / 4,
        "i2a_map": ((1 + 2 / 3) / 2 + 1 / 3 + (1 / 3 + 2 / 4) / 2 + 1) / 4,
    }
    assert set(scores) == set(metric_cols())
    for name, value in expected.items():
        assert abs(scores[name] - value) < 1e-6, (name, scores[name], value)


def test_runner_pieces():
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        # The dataset and the loader of one phase.
        roots = class_corpus(scratch / "corpus")
        settings = runner.EvalSettings(
            roots=roots,
            batch_size=4,
            num_workers=0,
            pool="cumulative",
            min_eval_samples=0,
            num_phases=3,
            classes_per_phase=2,
            seed=42,
        )
        assert len(runner._phase_dataset(settings, "forward", 1).text_classes) == 4
        assert runner._phase_dataset(settings, "reverse", 0).text_classes == ["class 4", "class 5"]
        loader = runner._phase_loader(runner._phase_dataset(settings, "forward", 0), settings)
        assert loader.drop_last is False and isinstance(
            loader.sampler, torch.utils.data.SequentialSampler
        )

        # The sample floor: a split of exactly the floor passes.
        assert runner.assert_sample_floor({0: [1, 2], 1: [3]}, "forward", 3) == 3
        raises(
            RuntimeStop,
            lambda: runner.assert_sample_floor({0: [1, 2], 1: [3]}, "forward", 4),
            "eval split has 3 samples across 2 forward phases",
            "eval.min_eval_samples",
        )

        # One registry entry over the phase grid.
        (scratch / "run" / "phase_1").mkdir(parents=True)
        (scratch / "run" / "phase_1" / "x.pth").touch()
        entry = runner.CheckpointEntry(root=scratch / "run", filename="x.pth", phases=(1, 2))
        cell = {name: 0.25 for name in metric_cols()}
        stubs = {
            "load_checkpoint": lambda path, device: path,
            "evaluate_checkpoint": lambda model, datasets, phases, settings, device: {
                p: cell for p in phases
            },
        }
        datasets = {0: None, 1: None, 2: None}
        with patched(runner, **stubs), contextlib.redirect_stdout(io.StringIO()):
            rows = runner.evaluate_entry(entry, "mine", datasets, (1,), settings, "cpu")
            assert [(row["train_phase"], row["eval_phase"]) for row in rows] == [
                (1, 0),
                (1, 1),
                (1, 2),
            ]
            assert (
                rows[0]["method"] == "mine"
                and rows[0]["pool"] == "cumulative"
                and rows[0]["a2t_r1"] == "0.250000"
            )
            seen = runner.evaluate_entry(
                entry, "mine", datasets, (1,), settings, "cpu", seen_only=True
            )
            assert [row["eval_phase"] for row in seen] == [0, 1]
            raises(
                FileNotFoundError,
                lambda: runner.evaluate_entry(entry, "mine", datasets, (1, 2), settings, "cpu"),
                "mine: no phase-2 checkpoint",
            )


def test_runner_command_line():
    seen = {}

    def evaluate_entry(entry, method, datasets, train_phases, settings, device, seen_only=False):
        seen.update(phases=tuple(train_phases), pool=settings.pool, seen_only=seen_only)
        return [
            {
                "method": method,
                "pool": settings.pool,
                "train_phase": 2,
                "eval_phase": 0,
                **{name: "0.100000" for name in metric_cols()},
            }
        ]

    seeds = []
    with (
        repository_stand_in(),
        contextlib.redirect_stdout(io.StringIO()),
        patched(
            runner,
            phase_datasets=lambda *a, **k: {},
            evaluate_entry=evaluate_entry,
            seed_everything=seeds.append,
        ),
    ):
        runner.main(
            [
                "--config",
                "checkpoints/registry_840.yaml",
                "--method",
                "normal",
                "--class-order",
                "reverse",
                "--phases",
                "2",
                "--pool",
                "cumulative",
                "--seen-phases-only",
                "--seed",
                "7",
                "--out",
                "out.csv",
            ]
        )
        rows = list(csv.DictReader(open("out.csv")))
    assert seen == {"phases": (2,), "pool": "cumulative", "seen_only": True} and seeds == [7]
    assert rows[0]["class_order"] == "reverse" and rows[0]["method"] == "normal"


#: R[k][j], the score of the phase-k model on phase j, the same for the six metrics.
MATRIX = {
    0: [0.30, 0.05, 0.08, 0.11],  # the bootstrap
    1: [0.10, 0.50, 0.20, 0.15],
    2: [0.12, 0.40, 0.60, 0.25],
    3: [0.14, 0.30, 0.65, 0.70],
}


def curves_file(path, runs, pool="per_phase"):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=runner.CSV_FIELDS)
        writer.writeheader()
        for method, matrix in runs:
            for k, row in matrix.items():
                if (method == "bootstrap") != (k == 0):
                    continue
                for j, value in enumerate(row):
                    writer.writerow(
                        {
                            "method": method,
                            "class_order": "forward",
                            "pool": pool,
                            "train_phase": k,
                            "eval_phase": j,
                            **{name: f"{value:.6f}" for name in metric_cols()},
                        }
                    )
    return path


def test_transfer_measures_by_hand():
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        curves = curves_file(scratch / "curves.csv", [("bootstrap", MATRIX), ("ewc", MATRIX)])
        row = next(
            csv.DictReader(
                transfer.summarize_curves(curves, scratch / "m.csv", num_phases=4).open()
            )
        )
        assert (row["method"], row["variant"], row["seeds"]) == ("EWC", "Base", "1")
        measured = {name: float(row[name]) for name in transfer.MEASURES}
        expected = {
            "avg": (0.30 + 0.65 + 0.70) / 3,  # the last model on phases 1 to 3
            "mft": (0.50 + 0.60 + 0.70) / 3,  # each model on its own phase
            "bwt": ((0.30 - 0.50) + (0.65 - 0.60)) / 2,  # last model minus the diagonal
            "forget": ((0.50 - 0.30) + (0.60 - 0.65)) / 2,  # best earlier model minus the last
            "fwt": ((0.20 - 0.08) + (0.25 - 0.11)) / 2,  # the model before, minus the bootstrap
        }
        for name, value in expected.items():
            assert abs(measured[name] - value) < 1e-6, (name, measured[name], value)

        # A row of several fitting seeds: the mean, and the sample standard deviation.
        second = {**MATRIX, 3: [0.14, 0.34, 0.65, 0.70]}
        curves = curves_file(
            scratch / "seeds.csv", [("bootstrap", MATRIX), ("ewc", MATRIX), ("ewc_s1", second)]
        )
        row = next(
            csv.DictReader(
                transfer.summarize_curves(
                    curves, scratch / "s.csv", num_phases=4, seed_runs={"ewc": ["ewc", "ewc_s1"]}
                ).open()
            )
        )
        assert row["seeds"] == "2" and abs(float(row["avg"]) - (0.55 + 1.69 / 3) / 2) < 1e-6
        assert abs(float(row["avg_std"]) - 0.009428) < 1e-6

        mixed = scratch / "mixed.csv"
        mixed.write_text(
            curves_file(scratch / "a.csv", [("bootstrap", MATRIX), ("ewc", MATRIX)]).read_text()
            + "ewc_s1,forward,cumulative,1,0,"
            + ",".join(["0.1"] * 6)
            + "\n"
        )
        raises(
            ValueError,
            lambda: transfer.summarize_curves(mixed, scratch / "x.csv", num_phases=4),
            "mixes candidate pools",
        )
        twice = scratch / "twice.csv"
        twice.write_text(
            curves.read_text() + "ewc,forward,per_phase,1,0," + ",".join(["0.1"] * 6) + "\n"
        )
        raises(
            ValueError,
            lambda: transfer.summarize_curves(twice, scratch / "x.csv", num_phases=4),
            "duplicate matrix cell (1, 0)",
        )
        short = curves_file(
            scratch / "short.csv", [("bootstrap", {0: [0.3, 0.05, 0.08]}), ("ewc", MATRIX)]
        )
        raises(
            ValueError,
            lambda: transfer.summarize_curves(short, scratch / "x.csv", num_phases=4),
            "missing FWT baseline",
            "eval phases [3]",
        )


def test_transfer_measures_of_a_method_of_ones_own():
    """A method outside the transfer table is measured when it is named, in rows under its key
    after the rows of the table, which stay as they are; unnamed, it is left out and the
    command says which option adds it."""
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        own = {**MATRIX, 3: [0.14, 0.34, 0.65, 0.70]}
        only = curves_file(scratch / "only.csv", [("bootstrap", MATRIX), ("my_method", own)])
        raises(
            ValueStop,
            lambda: quiet(transfer.summarize_curves, only, scratch / "x.csv", num_phases=4),
            "holds no transfer-table method",
            "--method KEY adds a method of the file",
            "the file holds my_method",
        )
        rows = list(
            csv.DictReader(
                transfer.summarize_curves(
                    only, scratch / "own.csv", num_phases=4, methods=["my_method"]
                ).open()
            )
        )
        assert [(row["method"], row["variant"], row["metric"]) for row in rows] == [
            ("my_method", "", metric) for metric in metric_cols()
        ]
        assert abs(float(rows[0]["avg"]) - (0.34 + 0.65 + 0.70) / 3) < 1e-6
        assert abs(float(rows[0]["bwt"]) - ((0.34 - 0.50) + (0.65 - 0.60)) / 2) < 1e-6

        both = curves_file(
            scratch / "both.csv", [("bootstrap", MATRIX), ("ewc", MATRIX), ("my_method", own)]
        )
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            table = transfer.summarize_curves(both, scratch / "table.csv", num_phases=4).read_text()
            added = transfer.summarize_curves(
                both, scratch / "added.csv", num_phases=4, methods=["my_method", "ewc"]
            ).read_text()
        assert (
            "skipping methods outside the transfer table: ['my_method']; --method KEY adds "
            "one of them to the measures"
        ) in printed.getvalue()
        assert table.count("\n") == 1 + 6 and "my_method" not in table
        assert added.startswith(table) and added.count("\n") == table.count("\n") + 6
        raises(
            ValueStop,
            lambda: quiet(
                transfer.summarize_curves,
                both,
                scratch / "x.csv",
                num_phases=4,
                methods=["my_method", "absent"],
            ),
            "--method names 'absent'",
            "holds no row of it",
            "bootstrap, ewc, my_method",
        )

        # The command line hands the named methods on, and its help says that they are added.
        handed = {}

        def summarize(curves, out, **settings):
            handed.update(settings)
            return out

        with patched(transfer, summarize_curves=summarize), contextlib.redirect_stdout(printed):
            transfer.main(
                [
                    "matrix",
                    "--curves",
                    str(only),
                    "--out",
                    str(scratch / "cli.csv"),
                    "--method",
                    "my_method",
                    "--method",
                    "other",
                ]
            )
            with contextlib.suppress(SystemExit):
                transfer.main(["matrix", "--help"])
        assert handed["methods"] == ["my_method", "other"]
        assert "adds a method of the curves file" in " ".join(printed.getvalue().split())


def test_subset_draw_is_seeded():
    with tempfile.TemporaryDirectory() as scratch:
        roots = class_corpus(Path(scratch) / "corpus", labels=2, per_label=8)

        def draw(seed):
            subset = build_eval_subset(
                roots.images,
                roots.wavs,
                roots.meta_csv,
                roots.ontology,
                samples_per_class=4,
                explicit_classes=["class 0", "class 1"],
                seed=seed,
            )
            return {
                name: tuple(Path(image).name for image, _ in pairs)
                for name, pairs in subset.samples.items()
            }

        first = draw(42)
        assert all(len(pairs) == 4 for pairs in first.values())
        assert draw(42) == first, "the same seed draws the same subset"
        assert any(draw(seed) != first for seed in (0, 1, 2))
        ending = "since dropping one silently would shift every later class onto the wrong color."
        message = raises(
            ValueStop,
            lambda: build_eval_subset(
                roots.images,
                roots.wavs,
                roots.meta_csv,
                roots.ontology,
                samples_per_class=40,
                explicit_classes=["class 0"],
            ),
            "13-pair eligibility floor",
            "Name classes that the ontology lists and that have at least 13 usable pairs",
        )
        assert message.endswith(ending), message
        message = raises(
            ValueStop,
            lambda: build_eval_subset(
                roots.images,
                roots.wavs,
                roots.meta_csv,
                roots.ontology,
                samples_per_class=4,
                explicit_classes=["class 0", "no such class", "class 1, class 2"],
            ),
            "['no such class (0 < 3)', 'class 1, class 2 (0 < 3)']",
            f"A count of 0 means that the name is not in the ontology {roots.ontology}",
            "because a comma list split a name that holds a comma",
        )
        assert message.endswith(ending), message


def test_manifest_of_a_draw_replays_it_or_stops():
    """A draw writes its manifest and a second run repeats it without the corpus. A file that
    cannot be read as the record of a draw stops with its name, and a folder stops before the
    corpus is read."""
    with tempfile.TemporaryDirectory() as scratch:
        roots = class_corpus(Path(scratch) / "corpus", labels=2)
        manifest = Path(scratch) / "manifest.json"

        def draw(corpus_root, manifest=manifest):
            return build_eval_subset(
                corpus_root / "img",
                corpus_root / "wav",
                corpus_root / "segments.csv",
                corpus_root / "ontology.json",
                explicit_classes=["class 0"],
                samples_per_class=3,
                with_background=True,
                manifest=manifest,
            )

        nowhere = Path(scratch) / "nowhere"
        first = draw(roots.images.parent)
        assert len(first.samples["class 0"]) == 3 and len(first.background) == 1
        assert draw(nowhere) == first
        for content in (b"", b"\x80\x81", roots.ontology.read_bytes(), b"{}"):
            manifest.write_bytes(content)
            assert raises(ValueStop, lambda: draw(nowhere)) == (
                f"the manifest cannot be read as the record of a draw: {manifest}. Name the file "
                f"of an earlier run to repeat its draw, or a path that does not exist yet to "
                f"record this one."
            ), content
        raises(
            FileExistsStop,
            lambda: draw(nowhere, manifest=roots.images),
            f"the manifest of this draw cannot replace a folder: {roots.images}. Move the folder "
            f"away, or name another path for the manifest.",
        )


def tsne_module():
    """alphawise.analysis.tsne, or None without matplotlib, which the figure modules need."""
    try:
        from alphawise.analysis import tsne
    except ImportError:
        return None
    return tsne


def test_figure_classes_are_named_by_the_command():
    """The t-SNE command takes at most as many classes as it has colors, and its help says what
    a class name may not hold."""
    tsne = tsne_module()
    if tsne is None:
        return
    palette = tsne.CLASS_PALETTE
    assert tsne.class_colors(len(palette)) == list(palette) and tsne.class_colors(0) == []
    raises(
        ValueStop,
        lambda: tsne.class_colors(len(palette) + 1),
        f"{len(palette) + 1} classes were given",
        f"the figure has {len(palette)} colors",
        "in --classes,",
        "(--manifest)",
    )
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        raises(SystemExit, lambda: tsne.main(["--help"]))
    assert "(a name that holds a comma cannot be given)" in " ".join(printed.getvalue().split())


def test_each_encoded_row_is_labeled_with_the_position_of_its_class():
    counts = (2, 1, 3)
    pairs = {
        name: tuple((f"{name}_{n}.jpg", f"{name}_{n}.wav") for n in range(count))
        for name, count in zip(CLASSES, counts)
    }

    def decode(path):
        return torch.ones(3)

    with patched(encode, _image_loader=lambda: decode, _audio_loader=lambda: decode):
        rows = encode.encode_subset(
            Stub(), EvalSubset(tuple(CLASSES), pairs, ()), modalities={"image", "audio", "text"}
        )
    labels = [index for index, count in enumerate(counts) for _ in range(count)]
    assert rows.image_labels.tolist() == labels and rows.audio_labels.tolist() == labels
    assert rows.text_labels.tolist() == list(range(len(CLASSES)))


class Toy(nn.Module):
    """A backbone of 22 state-dict entries: ten layers, one buffer and one scalar."""

    def __init__(self):
        super().__init__()
        self.visual = nn.Sequential(*[nn.Linear(2, 2) for _ in range(10)])
        self.register_buffer("window", torch.ones(3))
        self.logit_scale = nn.Parameter(torch.ones(()))


def loaded(state, path: Path):
    """The model the evaluation builds from ``state`` saved at ``path``, and what it printed."""
    torch.save(state, path)
    printed = io.StringIO()
    with patched(runner, build_audioclip=Toy), contextlib.redirect_stdout(printed):
        try:
            return runner.load_checkpoint(path, torch.device("cpu")), printed.getvalue()
        except RuntimeStop as stop:
            return stop, printed.getvalue()


def test_load_reports_what_differs_and_a_missing_tensor_stops():
    report = "  loaded checkpoint.pth: {} of the 22 tensors of the backbone missing{}, {}\n"
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "checkpoint.pth"
        state = {name: torch.randn_like(value) for name, value in Toy().state_dict().items()}
        model, printed = loaded(
            {"model_state_dict": {f"module.{name}": value for name, value in state.items()}}, path
        )
        assert not model.training and printed == "", "a whole checkpoint loads without a line"
        assert all(torch.equal(value, state[name]) for name, value in model.state_dict().items())

        # One layer of ten is absent: its two tensors would keep the built model's values.
        first_layer = ("visual.0.weight", "visual.0.bias")
        partial = {name: value for name, value in state.items() if name not in first_layer}
        stop, printed = loaded(partial, path)
        assert printed == report.format(2, " (visual.0.weight, visual.0.bias)", "0 unexpected")
        assert isinstance(stop, RuntimeError), stop
        for needle in (
            f"{path} lacks 2 of the 22 tensors of the backbone (visual.0.weight, visual.0.bias)",
            "the values of the freshly built backbone",
            "'model_state_dict'",
            "'state_dict'",
            "'module.' or 'base.'",
        ):
            assert needle in str(stop), (needle, stop)
        # The layer under another name is reported from both sides.
        renamed = {
            **partial,
            "head.weight": state["visual.0.weight"],
            "head.bias": state["visual.0.bias"],
        }
        stop, printed = loaded(renamed, path)
        assert printed == report.format(
            2, " (visual.0.weight, visual.0.bias)", "2 unexpected (head.weight, head.bias)"
        ), printed
        assert "the 2 tensors it holds beyond the backbone's may be the missing ones" in str(stop)
        # A buffer counts like a parameter, and so does a scalar such as a temperature.
        for absent in ("window", "logit_scale"):
            stop, _ = loaded({name: value for name, value in state.items() if name != absent}, path)
            assert f"lacks 1 of the 22 tensors of the backbone ({absent})" in str(stop), stop
        # More names than a line lists: the first ten, then the count of the rest.
        stop, printed = loaded({name: state[name] for name in ("window", "logit_scale")}, path)
        names = ", ".join(
            f"visual.{layer}.{part}" for layer in range(5) for part in ("weight", "bias")
        )
        assert printed == report.format(20, f" ({names} and 10 more)", "0 unexpected"), printed
        assert f"lacks 20 of the 22 tensors of the backbone ({names} and 10 more)" in str(stop)
        # Exactly as many names as a line lists: all of them, and no count of a rest.
        stop, _ = loaded(
            {name: value for name, value in state.items() if name not in names.split(", ")}, path
        )
        assert f"lacks 10 of the 22 tensors of the backbone ({names}). They" in str(stop), stop
        # One name more than a line lists: the first ten, then the count of the one that is left.
        absent = [name for name in state if name in (*names.split(", "), "window")]
        stop, _ = loaded({name: value for name, value in state.items() if name not in absent}, path)
        assert (
            f"lacks 11 of the 22 tensors of the backbone ({', '.join(absent[:10])} and 1 more). "
            "They" in str(stop)
        ), stop

        # A tensor beyond the backbone's is reported and the checkpoint loads.
        model, printed = loaded({**state, "head.weight": torch.ones(1)}, path)
        assert isinstance(model, Toy), model
        assert printed == report.format(0, "", "1 unexpected (head.weight)"), printed


def test_evaluation_reads_its_split_once():
    """The phases of one evaluation share one read of the split, and each holds what a read of
    its own gives, in both class orders and under both pools."""
    with tempfile.TemporaryDirectory() as scratch:
        settings = runner.EvalSettings(
            roots=class_corpus(Path(scratch) / "corpus"),
            batch_size=4,
            num_workers=0,
            pool="per_phase",
            min_eval_samples=0,
            num_phases=3,
            classes_per_phase=2,
            seed=42,
        )
        load = Corpus.load
        for order, pool in itertools.product(CLASS_ORDERS, POOLS):
            asked, reads = dataclasses.replace(settings, pool=pool), []
            with patched(Corpus, load=lambda roots: reads.append(roots) or load(roots)):
                datasets = runner.phase_datasets(asked, order)
            assert len(reads) == 1 and list(datasets) == [0, 1, 2], (order, pool, reads)
            for phase, dataset in datasets.items():
                alone = runner._phase_dataset(asked, order, phase)
                assert len(alone) and dataset.samples == alone.samples, (order, pool, phase)
                assert dataset.text_classes == alone.text_classes, (order, pool, phase)


def test_evaluation_phase_without_a_sample_stops():
    """A phase whose pool holds no clip, the first or the last, stops when the evaluation
    data is built, before any checkpoint is loaded."""
    with tempfile.TemporaryDirectory() as scratch:
        complete = corpus(Path(scratch) / "complete")
        one_phase_only = {
            phase: corpus(
                Path(scratch) / f"without_phase_{phase}",
                on_disk={clip: label for clip, label in CLIPS.items() if label not in labels},
            )
            for phase, labels in ((0, ("/t/0", "/t/1")), (1, ("/t/2", "/t/3")))
        }
        settings = runner.EvalSettings(
            roots=complete,
            batch_size=4,
            num_workers=0,
            pool="per_phase",
            min_eval_samples=0,
            num_phases=2,
            classes_per_phase=2,
            seed=42,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            datasets = runner.phase_datasets(settings, "forward")
            assert [len(datasets[phase]) for phase in (0, 1)] == [4, 2]
            for phase, roots in one_phase_only.items():
                raises(
                    ValueStop,
                    lambda: runner.phase_datasets(
                        dataclasses.replace(settings, roots=roots), "forward"
                    ),
                    f"phase {phase}: no evaluation triplet found under {roots.images}",
                    "a phase without a clip of its classes cannot be scored",
                    "data.eval.*",
                    "continual.num_phases",
                )


if __name__ == "__main__":
    test_retrieval_metrics_by_hand()
    test_runner_pieces()
    test_runner_command_line()
    test_transfer_measures_by_hand()
    test_transfer_measures_of_a_method_of_ones_own()
    test_subset_draw_is_seeded()
    test_manifest_of_a_draw_replays_it_or_stops()
    test_figure_classes_are_named_by_the_command()
    test_each_encoded_row_is_labeled_with_the_position_of_its_class()
    test_load_reports_what_differs_and_a_missing_tensor_stops()
    test_evaluation_reads_its_split_once()
    test_evaluation_phase_without_a_sample_stops()
    print(
        "eval OK: the six retrieval metrics by hand, the pieces and the command line of the "
        "runner, one read of the split for all phases, "
        "the five transfer measures by hand, the seeded subset draw with the classes "
        "of the t-SNE figure, the class label of each encoded embedding, a load that differs "
        "from the backbone reported with a stop on a missing tensor, and a stop on a phase of "
        "the evaluation split without a sample"
    )
