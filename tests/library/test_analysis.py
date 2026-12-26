"""The numbers of the results table on a curves file written out here, the classification of
coefficient names for the profile figure, and the writers of coefficient files outside
alphawise/fusion against the one reader.

    python tests/library/test_analysis.py      (or: python -m pytest tests)
"""

import contextlib
import csv
import io
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import alphawise.fusion.core as core  # noqa: E402
from alphawise.analysis.coefficients import NUM_COEFFICIENTS, read_alphas  # noqa: E402
from alphawise.analysis.tables import _transfer_cells, render_results_table  # noqa: E402
from alphawise.config import load  # noqa: E402
from alphawise.eval.runner import CSV_FIELDS  # noqa: E402
from alphawise.naming import metric_cols  # noqa: E402
from alphawise.utils.checks import FileNotFoundStop, ValueStop  # noqa: E402
from support import (  # noqa: E402
    SCRIPTS,
    FitterSpy,
    LoaderSpy,
    Recorder,
    build_toy,
    class_corpus,
    corpus_overrides,
    load_module,
    patched,
    profile_module,
    raises,
    repository_stand_in,
    toy_checkpoints,
)


#: method -> train phase -> the scores on eval phases 0, 1, 2 (the cell above the diagonal of
#: phase 1 belongs to the transfer matrix and must not enter the table).
CURVES = {
    "normal": {1: [0.10, 0.30, 0.90], 2: [0.20, 0.40, 0.60]},  # phase scores 0.20, 0.40
    "ewc": {1: [0.30, 0.50, 0.95], 2: [0.10, 0.30, 0.50]},  # 0.40, 0.30
    "alphawise_n_ewc": {1: [0.40, 0.60, 0.99], 2: [0.30, 0.50, 0.70]},  # 0.50, 0.50
    "alphawise_n_ewc_s0": {1: [0.42, 0.62, 0.99], 2: [0.32, 0.52, 0.72]},  # 0.52, 0.52
}


def curves_file(path, methods, pool="per_phase", also=None):
    """The curves file of ``methods``, and of each key of ``also`` with the scores of the method
    of CURVES that its value names."""
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for method, source in [(method, method) for method in methods] + list((also or {}).items()):
            for train_phase, row in CURVES[source].items():
                for eval_phase, value in enumerate(row):
                    writer.writerow(
                        {
                            "method": method,
                            "class_order": "forward",
                            "pool": pool,
                            "train_phase": train_phase,
                            "eval_phase": eval_phase,
                            **{name: f"{value:.6f}" for name in metric_cols()},
                        }
                    )
    return path


class Settings(dict):
    def get(self, dotted, default=None):
        return super().get(dotted, default)


def test_results_table_numbers():
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        curves = curves_file(scratch / "curves.csv", ["normal", "ewc", "alphawise_n_ewc"])
        csv_path, md_path, tex_path = render_results_table(curves, scratch / "out")
        rows = {row["method"]: row for row in csv.DictReader(csv_path.open())}
        assert list(rows) == ["ewc", "normal", "alphawise_n_ewc"]
        cells = {
            method: (row["a2t_avg_r1"], row["a2t_last_r1"], row["i2t_avg_map"], row["i2t_last_map"])
            for method, row in rows.items()
        }
        assert cells == {
            "ewc": ("0.3500", "0.3000", "0.3500", "0.3000"),
            "normal": ("0.3000", "0.4000", "0.3000", "0.4000"),
            "alphawise_n_ewc": ("0.5000", "0.5000", "0.5000", "0.5000"),
        }, cells
        text = md_path.read_text()
        assert "**0.5000**" in text and "**0.3000**" not in text and "**0.3500**" not in text, (
            "bold marks the best value of a column"
        )
        gain = next(line for line in text.splitlines() if "gain over the better endpoint" in line)
        assert gain.count("+0.1500") == 6 and gain.count("+0.1000") == 6, gain
        assert r"\textbf{0.5000}" in tex_path.read_text()

        # A row averaged over fitting seeds: the mean, and the sample standard deviation.
        seeds = curves_file(scratch / "seeds.csv", list(CURVES))
        cfg = Settings(
            {"artifact.seed_runs": {"alphawise_n_ewc": ["alphawise_n_ewc", "alphawise_n_ewc_s0"]}}
        )
        averaged = {
            row["method"]: row
            for row in csv.DictReader(
                render_results_table(seeds, scratch / "seeded", cfg)[0].open()
            )
        }
        row = averaged["alphawise_n_ewc"]
        assert (row["a2t_avg_r1"], row["seeds"], row["a2t_avg_r1_std"]) == ("0.5100", "2", "0.0141")

        declared = Settings({"artifact.methods": ["ewc", "lwf"]})
        raises(
            ValueError,
            lambda: render_results_table(curves, scratch / "x", declared),
            "'lwf' is declared by the artifact config",
        )
        window = Settings({"artifact.table.phases": [0, 1]})
        raises(
            ValueError,
            lambda: render_results_table(curves, scratch / "x", window),
            "includes the phase-0 bootstrap",
        )
        mixed = scratch / "mixed.csv"
        mixed.write_text(
            curves.read_text() + "ewc,forward,cumulative,3,0," + ",".join(["0.1"] * 6) + "\n"
        )
        raises(
            ValueError, lambda: render_results_table(mixed, scratch / "x"), "mixes candidate pools"
        )

    assert _transfer_cells(0.1, 0.2, +1) == ("$+0.1000$", r"$\mathbf{+0.2000}$", "$+0.1000$")
    assert _transfer_cells(0.2, 0.1, +1) == (r"$\mathbf{+0.2000}$", "$+0.1000$", "$-0.1000$")


def test_coefficient_names_of_the_profile():
    try:
        from alphawise.analysis import alpha_profile
    except ImportError:  # the figure modules need matplotlib, the analysis extra
        return
    classify = alpha_profile.classify_alpha_key
    assert classify("visual#transformer#resblocks#3#attn#out_proj#weight") == (
        "Image",
        3,
        "Attention W",
    )
    assert classify("visual#transformer#resblocks#3#attn#in_proj_weight") == (
        "Image",
        3,
        "Attention W",
    )
    assert classify("visual#transformer#resblocks#3#attn#in_proj_bias") == (
        "Image",
        3,
        "Other biases",
    )
    assert classify("transformer#resblocks#11#mlp#c_fc#weight") == ("Text", 11, "MLP / Conv W")
    assert classify("transformer#resblocks#0#ln_1#bias") == ("Text", 0, "Norm scale+bias")
    assert classify("audio#layer1#0#conv1#weight") == ("Audio", 0, "MLP / Conv W")
    assert classify("audio#layer3#2#conv1#weight") == ("Audio", 9, "MLP / Conv W")
    assert classify("audio#layer4#1#bn2#weight") == ("Audio", 14, "Norm scale+bias")
    assert classify("audio#fbsp#weight") == ("Audio", None, None)
    assert classify("token_embedding#weight") == ("Text", None, None)
    raises(KeyError, lambda: classify("logit_scale_at"), "excluded from the profile")
    raises(ValueError, lambda: classify("encoder#layer#0#weight"), "unclassifiable parameter key")
    cells = {("Image", "Attention W", 0): [0.2, 0.4], ("Image", "Attention W", 1): [0.6]}
    assert np.allclose(
        alpha_profile._block_curve(cells, "Image", "Attention W", 2, "here"), [0.3, 0.6]
    )
    raises(
        ValueError,
        lambda: alpha_profile._block_curve(cells, "Image", "Attention W", 3, "here"),
        "missing blocks [2]",
    )


class ToyCLIP(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = nn.Linear(2, 2, bias=False)
        self.transformer = nn.Linear(2, 2, bias=False)
        self.logit_scale = nn.Parameter(torch.zeros(()))


def build_toy_clip(checkpoint=None):
    model = ToyCLIP()
    model.load_state_dict(torch.load(checkpoint))
    return model


def test_profile_refuses_another_coefficient_count():
    try:
        from alphawise.analysis import alpha_profile
    except ImportError:  # the figure modules need matplotlib, the analysis extra
        return
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch) / "phase_1"
        folder.mkdir()
        torch.save(
            {"beta": {"visual#proj": torch.tensor(0.0), "logit_scale": torch.tensor(0.0)}},
            folder / "learned_alphas.pth",
        )
        raises(
            ValueStop,
            lambda: alpha_profile._profile_from_files(
                "a run of one's own", (1,), [folder / "learned_alphas.pth"]
            ),
            "2 coefficients, expected 499",
        )


def test_clip_fixed_blend_and_its_coefficient_file():
    import alphawise.continual_clip.interpolate as clip_interpolate
    from alphawise.continual_clip.optimize_alpha import fixed_blend

    with (
        tempfile.TemporaryDirectory() as scratch,
        patched(clip_interpolate, build_clip=build_toy_clip),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        scratch = Path(scratch)
        states = []
        for seed in (1, 2):
            generator = torch.Generator().manual_seed(seed)
            states.append(
                {
                    name: torch.randn(value.shape, generator=generator)
                    for name, value in ToyCLIP().state_dict().items()
                }
            )
            torch.save(states[-1], scratch / f"endpoint_{seed}.pth")
        un, reg = states
        written = fixed_blend(
            str(scratch / "endpoint_1.pth"),
            str(scratch / "endpoint_2.pth"),
            0.3,
            str(scratch / "blend"),
            {},
            "cpu",
        )
        merged = torch.load(written)["model_state_dict"]
        for name in un:
            assert torch.allclose(merged[name], 0.3 * un[name] + 0.7 * reg[name], atol=1e-6), name
        stored = torch.load(scratch / "blend" / "learned_alphas.pth")
        assert set(stored) >= {"beta", "alphas", "report", "endpoints", "kind", "fixed_alpha"}
        alphas = read_alphas(scratch / "blend" / "learned_alphas.pth", expected_count=3)
        assert set(alphas) == {"visual#weight", "transformer#weight", "logit_scale"}
        assert all(abs(value - 0.3) < 1e-6 for value in alphas.values())
        assert np.allclose(np.load(scratch / "blend" / "alpha.npy"), 0.3)
        whole = torch.load(
            fixed_blend(
                str(scratch / "endpoint_1.pth"),
                str(scratch / "endpoint_2.pth"),
                1.0,
                str(scratch / "one"),
                {},
                "cpu",
            )
        )["model_state_dict"]
        assert all(torch.equal(whole[name], un[name]) for name in un), (
            "alpha 1 is the plastic endpoint"
        )


def test_tied_fits_and_their_files():
    granularity = load_module(SCRIPTS / "granularity.py")
    matched = load_module(SCRIPTS / "matched_updates.py")
    decomposition = load_module(SCRIPTS / "alpha_decomposition.py")
    with tempfile.TemporaryDirectory() as scratch, contextlib.redirect_stdout(io.StringIO()):
        scratch = Path(scratch)
        with patched(core, build_audioclip=build_toy):
            un_path, reg_path = toy_checkpoints(scratch)
            un, reg = torch.load(un_path), torch.load(reg_path)
            tied = granularity.TiedInterpolation(
                un_path, reg_path, "global", init_alpha=0.3, device="cpu"
            )
            assert list(tied.beta) == ["global"] and tied.alpha_report()["coefficients"] == 1
            merged = tied.materialize()
            for name in ("visual.weight", "audio.weight", "token_embedding.weight", "logit_scale"):
                assert torch.allclose(merged[name], 0.3 * un[name] + 0.7 * reg[name], atol=1e-6), (
                    name
                )
            by_type = granularity.TiedInterpolation(un_path, reg_path, "type", device="cpu")
            assert sorted(by_type.beta) == ["temperature", "weight"]
            element = granularity.TiedInterpolation(un_path, reg_path, "element", device="cpu")
            assert element.alpha_report()["coefficients"] == 13

        roots = class_corpus(scratch / "corpus")
        cfg = load(
            "fusion/normal_ewc.yaml",
            env={},
            cli_overrides={
                "data.train.img_root": str(roots.images),
                "data.train.wav_root": str(roots.wavs),
                "data.train.meta_csv": str(roots.meta_csv),
                "data.ontology": str(roots.ontology),
                "data.train_clips": None,
                "continual.classes_per_phase": 2,
                "fusion.data.memory_size": 8,
                "fusion.fit.batch_size": 4,
                "fusion.fit.epochs": 3,
                "train.dataloader.num_workers": 0,
            },
        )

        class Tied(Recorder):
            group_of = {"w": "global"}

            def alpha_report(self):
                return {"coefficients": 1}

            def per_tensor_alpha(self):
                return {"w": 0.5}

        with patched(
            granularity, TiedInterpolation=Tied, DataLoader=LoaderSpy, CoefficientFitter=FitterSpy
        ):
            granularity.fit_phase(cfg, 2, "global", scratch / "tied")
        stored = torch.load(scratch / "tied" / "learned_alphas.pth")
        assert (
            stored["granularity"] == "global"
            and FitterSpy.made[-1].model.kwargs["expected_count"] == 499
        )
        raises(
            ValueError,
            lambda: read_alphas(scratch / "tied" / "learned_alphas.pth"),
            "not a tensor-wise fit (granularity 'global'",
        )

        with patched(
            matched,
            TensorWiseInterpolation=Recorder,
            DataLoader=LoaderSpy,
            CoefficientFitter=FitterSpy,
        ):
            matched.fit_phase(cfg, 2, 8, scratch / "matched")
        stored = torch.load(scratch / "matched" / "learned_alphas.pth")
        # Three epochs of the reference fit at phase 2: (8 + 8 // 2) // 4 = 3 updates each.
        assert (
            stored["updates"] == 9
            and list(stored["beta"]) == ["w"]
            and stored["reference_memory"] == 8
        )
        assert read_alphas(scratch / "matched" / "learned_alphas.pth") == {"w": 0.5}

        torch.save(
            {"beta": {"a#b": torch.tensor(0.0)}, "alphas": {"a.b": 0.5}}, scratch / "plain.pth"
        )
        raises(
            ValueStop,
            lambda: decomposition.learned_alphas(scratch / "plain.pth"),
            "1 coefficients, expected 499",
        )
        with patched(decomposition, NUM_COEFFICIENTS=1):
            assert decomposition.learned_alphas(scratch / "plain.pth") == {"a.b": 0.5}


def curves_module():
    """alphawise.analysis.curves, or None without matplotlib, which the figure modules need."""
    try:
        from alphawise.analysis import curves
    except ImportError:
        return None
    return curves


def test_set_names_the_location_an_analysis_reads():
    """--set names the run that the decomposition and the coefficient profile read, and the data
    that the example script reads. Nothing is there, so each command stops and names the place
    where it looked."""
    decomposition = load_module(SCRIPTS / "alpha_decomposition.py")
    example = load_module(SCRIPTS / "retrieval_example.py")
    profile = profile_module()  # None without matplotlib
    with repository_stand_in() as scratch:
        run = scratch / "my run"
        registered = f"checkpoints.registry.forward.alphawise_n_ewc.root={run}"
        commands = [(decomposition, ["--method", "alphawise_n_ewc", "--phases", "1"])]
        if profile is not None:
            registry = ["--config", "checkpoints/registry_840.yaml"]
            commands.append((profile, [*registry, "--pairs", "normal_ewc", "--out-dir", "figure"]))
        for script, argv in commands:
            raises(
                FileNotFoundStop,
                lambda: script.main([*argv, "--set", registered]),
                f"no coefficient file at {run}",
            )
        data = corpus_overrides(class_corpus(scratch / "corpus"), "eval")
        data["data.eval.img_root"] = scratch / "no images"
        sets = [arg for key, value in data.items() for arg in ("--set", f"{key}={value}")]
        asked = ["--config", "checkpoints/registry_840.yaml", "--method", "alphawise_n_ewc"]
        raises(
            FileNotFoundStop,
            lambda: example.main([*asked, "--search", "--out", "example.json", *sets]),
            f"no *.jpg under {scratch / 'no images'}",
        )


def test_run_of_one_coefficient_stops_two_analyses():
    """A fixed blend writes the same coefficient for every tensor, so the coefficients have zero
    variance. The variance decomposition and the agreement of two runs stop with a message that
    says so, instead of printing NaN."""
    with repository_stand_in() as scratch:
        file = scratch / "fixed" / "phase_1" / "learned_alphas.pth"
        file.parent.mkdir(parents=True)
        names = (f"visual#transformer#resblocks#0#{i}" for i in range(NUM_COEFFICIENTS))
        logits = {name: torch.tensor(0.0) for name in names}
        torch.save({"beta": logits, "alphas": dict.fromkeys(logits, 0.5)}, file)
        run = str(scratch / "fixed")
        registered = f"checkpoints.registry.forward.alphawise_n_ewc.root={run}"
        decomposed = ["--method", "alphawise_n_ewc", "--set", registered]
        for name, argv, source in (
            ("alpha_decomposition", decomposed, "the run that --method names"),
            ("coefficient_agreement", ["--ref", run, run], file),
        ):
            script = load_module(SCRIPTS / f"{name}.py")
            raises(
                ValueStop,
                lambda: script.main([*argv, "--phases", "1"]),
                f"{source} holds the same coefficient, 0.5",
                "Name a run with fitted coefficients",
            )


def test_tensor_without_an_entry_leaves_the_means_numbers():
    """The share that the Fisher merge prints counts entries, not tensors, and the report of an
    element-wise fit averages the tensors that have a coefficient."""
    fisher = load_module(SCRIPTS / "fisher_merge.py")
    granularity = load_module(SCRIPTS / "granularity.py")
    ones, none = torch.ones(3), torch.ones(0)
    larger = {"a": torch.tensor([2.0, 0.0, 0.0]), "b": torch.tensor([2.0]), "empty": none}
    share = fisher.plastic_share(larger, {"a": ones, "b": torch.ones(1), "empty": none})
    assert share == 2 / 4, "two of the four entries, not the mean of one third and one"

    def build_with_empty(checkpoint=None):
        model = build_toy(checkpoint)
        model.empty = torch.nn.Parameter(none)
        return model

    with tempfile.TemporaryDirectory() as scratch:
        with patched(core, build_audioclip=build_with_empty):
            fit = granularity.TiedInterpolation(
                *toy_checkpoints(scratch), "element", init_alpha=0.25, device="cpu"
            )
    report = fit.alpha_report()
    assert abs(report["mean"] - 0.25) < 1e-6 and report["std"] < 1e-6, report
    assert set(fit.alphas()) - set(fit.per_tensor_alpha()) == {"empty"}


def test_retention_figure_of_other_methods():
    """The figure draws the series of the paper and says which methods of one's own it leaves
    out, not the rows of the paper it leaves out on purpose; a method that --method names is
    added under its key, and the axes of the paper grow only for a drawn point outside them."""
    curves = curves_module()
    if curves is None:
        return
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        file = curves_file(scratch / "curves.csv", list(CURVES))
        loaded = curves.load_phase_curves(file)["forward"]

        def render(*flags, source=file):
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                curves.main(
                    [
                        "--curves",
                        str(source),
                        "--out-dir",
                        str(scratch / "figures"),
                        "--metric",
                        "r1",
                        "--format",
                        "png",
                        *flags,
                    ]
                )
            return printed.getvalue()

        assert "not drawn" not in render(), "N and a seed run of a method of the paper are no news"
        # The bootstrap and a seed run of a method of the paper are silent, one's own method
        # and a seed run of it are not.
        also = {"bootstrap": "normal", "ewc_s1": "ewc", "mine": "ewc", "mine_s0": "ewc"}
        own = curves_file(scratch / "own.csv", list(CURVES), also=also)
        printed = render(source=own)
        assert (
            f"note: 2 method(s) of {own} are not drawn: mine, mine_s0; --method "
            f"KEY adds one of them to the figure"
        ) in printed, printed
        for key in curves.METHOD_LABELS:
            for run in (key, f"{key}_s0", f"{key}_s42"):
                assert curves.undrawn_methods([run], [], {}) == [], run
        listed = ["ewc_s", "ewc_s1x", "ewc_x1", "mine_s1"]
        assert curves.undrawn_methods(["bootstrap", *listed], [], {}) == listed
        assert (scratch / "figures" / "retention_curves_r1.png").stat().st_size > 0
        # The runs of a drawn seed group are drawn as their mean, so they are not left out.
        seeds = scratch / "seeds.yaml"
        seeds.write_text(
            "artifact:\n  seed_runs:\n    alphawise_n_ewc: [alphawise_n_ewc, alphawise_n_ewc_s0]\n"
        )
        assert "not drawn" not in render("--config", str(seeds)), "N is a method of the paper"
        assert "not drawn" not in render("--method", "alphawise_n_ewc_s0")
        raises(
            ValueStop,
            lambda: render("--method", "normal", "--method", "absent"),
            "--method names absent",
            "holds no forward row of it",
            "the methods of the file are normal, ewc",
        )

        # An added method is a line of the panel, under its key, beside the series of the paper.
        for methods, labels in (
            ((), ["EWC", "AlphaWiSE (N+EWC)"]),
            (("normal",), ["EWC", "AlphaWiSE (N+EWC)", "normal"]),
        ):
            figure, axis = curves.plt.subplots()
            curves._draw_panel(axis, loaded, "a2t_avg_r1", None, curves.series_styles(methods))
            assert axis.get_legend_handles_labels()[1] == labels, methods
            curves.plt.close(figure)
        # The gap of the paper's two families is read at the last phase that both reach, whatever an
        # added method does: here one runs to phase 9, and in the second round ewc ends a phase
        # early.
        column = "a2t_avg_r1"
        far = {phase: {column: 0.3} for phase in range(1, 10)}
        for dropped, last in ((None, 2), (2, 1)):
            held = {
                **loaded,
                "far": far,
                "ewc": {p: v for p, v in loaded["ewc"].items() if p != dropped},
            }
            figure, axis = curves.plt.subplots()
            curves._draw_panel(axis, held, column, None, curves.series_styles(("far",)))
            ours, base = (held[key][last][column] for key in ("alphawise_n_ewc", "ewc"))
            assert [(text.get_text(), text.xy) for text in axis.texts] == [
                (f"{ours - base:+.3f}", (last + 0.15, (ours + base) / 2))
            ], dropped
            curves.plt.close(figure)
        figure_file = scratch / "figures" / "retention_curves_r1.png"
        render()
        plain = figure_file.read_bytes()
        render()
        assert figure_file.read_bytes() == plain, "the same input gives the same file"
        render("--method", "normal")
        assert figure_file.read_bytes() != plain, "the added method is in the figure"

        # The styles: those of the paper, then the added method under its key.
        assert curves.series_styles() == curves.CURVE_STYLES
        added = curves.series_styles(["normal", "ewc", "normal"])[len(curves.CURVE_STYLES) :]
        assert [(style[0], style[1], style[-1]) for style in added] == [
            ("normal", "normal", "added")
        ]
        # The axes: the phases 1 to 7 and the fixed range of the paper, wider only for a drawn
        # point outside them.
        assert curves.phase_range(loaded, curves.CURVE_STYLES) == (1, 7)
        longer = {"ewc": {phase: {} for phase in range(0, 10)}}
        assert curves.phase_range(longer, curves.CURVE_STYLES) == (0, 9)
        assert curves.phase_range(longer, ()) == (1, 7)
        assert curves.value_range("r1", [0.1, 0.5]) == curves.YLIM["r1"] == (0.0, 0.68)
        assert curves.value_range("r1", []) == curves.YLIM["r1"]
        low, high = curves.value_range("r1", [0.1, 0.9])
        assert low == 0.0 and 0.9 < high < 1.0
        low, high = curves.value_range("map", [0.01, 0.5])
        assert low < 0.01 and high == 0.62


def test_scripts_bound_to_the_names_of_the_paper_say_so():
    """Two scripts read the paper's protocol by name: the seed table averages the task phases
    1 to 7, and the example search finds its models by the start of their keys. On other
    input each stops with the reason instead of a KeyError or an empty result."""
    variance = load_module(SCRIPTS / "seed_variance.py")
    with tempfile.TemporaryDirectory() as scratch:
        file = curves_file(Path(scratch) / "short.csv", ["ewc"])
        raises(
            ValueStop,
            lambda: variance.numbers(file, {}),
            "ewc has no row of train phase 3, 4, 5, 6, 7",
            "the task phases 1 to 7",
        )
        example = load_module(SCRIPTS / "retrieval_example.py")
        raises(
            ValueStop,
            lambda: example.main(
                [
                    "--config",
                    "checkpoints/registry_840.yaml",
                    "--method",
                    "mine",
                    "--method",
                    "theirs",
                    "--search",
                    "--out",
                    str(Path(scratch) / "examples.json"),
                ]
            ),
            "--search scores a clip by which of its models are right",
            "alphawise, normal, wiseft, ewc",
            "None of --method mine theirs",
        )


if __name__ == "__main__":
    test_results_table_numbers()
    test_coefficient_names_of_the_profile()
    test_profile_refuses_another_coefficient_count()
    test_clip_fixed_blend_and_its_coefficient_file()
    test_tied_fits_and_their_files()
    test_set_names_the_location_an_analysis_reads()
    test_run_of_one_coefficient_stops_two_analyses()
    test_tensor_without_an_entry_leaves_the_means_numbers()
    test_retention_figure_of_other_methods()
    test_scripts_bound_to_the_names_of_the_paper_say_so()
    print(
        "analysis OK: the cells, the bold and the gain of the results table, the seed mean and its "
        "spread, the blocks of the coefficient profile, the coefficient files of the CLIP blend, the "
        "tied fits and the matched updates read back by the one reader, the figure of other "
        "methods, a share over entries and a mean over the tensors that have a coefficient, a "
        "stop on coefficients that are all equal, the location that --set names, and the scripts "
        "bound to the paper's names"
    )
