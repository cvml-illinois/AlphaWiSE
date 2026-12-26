"""Helpers shared by the library and the paper tests: a stand-in for the repository root, a
patch of module attributes, two small corpora on disk, the trainer's and the fit's main run with
their expensive calls stubbed, the trace of the README chain, a script of the experiments folder
imported from its file and run until it has resolved its checkpoints, a toy backbone, and for
the class-incremental benchmarks a metadata file in the UrbanSound8K layout and a tokenizer that
needs no vocabulary file."""

import contextlib
import functools
import importlib.util
import io
import json
import os
import tempfile
import zlib
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]
_PREFIXES = ("ALPHAWISE", "AUDIOSET")
# The suite pins what every command does without the variable that turns --overwrite on, so
# a shell that exports it runs the same tests; a test of the variable sets it for itself.
os.environ.pop("ALPHAWISE_OVERWRITE", None)

#: The two shipped clip lists, as configs name them.
FIRST_LIST = "splits/train_clips_normal_ewc_lwf.txt"
SECOND_LIST = "splits/train_clips_icarl_der_cclip.txt"

#: The README's fit command: its config, and its --out-dir argument as the README types it.
FIT_CONFIG = REPO / "configs/fusion/normal_ewc.yaml"
FIT_OUT_DIR = "checkpoints/alphawise_n_ewc_forward"
REVERSE_FIT = REPO / "experiments/analysis/configs/fusion/normal_ewc_reverse.yaml"
REGISTRY = REPO / "configs/checkpoints/registry_840.yaml"
SCRIPTS = REPO / "experiments/analysis"
FUSION_FOLDERS = (REPO / "configs/fusion", SCRIPTS / "configs/fusion")
#: The eight experiment scripts that read the endpoints of fusion.source, with the arguments
#: each main needs besides --config and its phases.
ENDPOINT_SCRIPTS = {
    "barrier": ("--out", "barrier.json"),
    "compute_cost": ("--out", "cost.json"),
    "fisher_merge": ("--out-dir", "merged/fisher_merge"),
    "granularity": ("--granularity", "tensor", "--out-dir", "fits/granularity"),
    "magmax": ("--out-dir", "merged/magmax"),
    "matched_updates": ("--out-dir", "fits/matched_updates"),
    "task_arithmetic": ("--out-dir", "merged/task_arithmetic"),
    "ties_merge": ("--out-dir", "merged/ties_merge"),
}
#: A fixed coefficient reads no data and fits nothing; no path key changes.
NO_DATA = ["--set", "fusion.alpha=0.5", "--set", "fusion.fit.epochs=0"]

LABELS = ["/t/0", "/t/1", "/t/2", "/t/3"]
#: Clip ids, among them ids that start with "Y" or hold "_" and "-", at either end too.
CLIPS = {
    "Yabcdefghij": "/t/0",
    "_bc-defgh_j": "/t/1",
    "abcdefghij_": "/t/2",
    "-bcdefghijk": "/t/3",
    "klmnopqrstu": "/t/0",
    "Y0123456789": "/t/1",
}
FORMS = {"Y<id>": "Y{}.wav", "<id>": "{}.wav", "<id>_<start>_<end>": "{}_30.000_40.000.wav"}


@contextlib.contextmanager
def repository_stand_in():
    """An empty working directory and no ALPHAWISE_* or AUDIOSET_* variable, restored after."""
    saved = {k: v for k, v in os.environ.items() if k.startswith(_PREFIXES)}
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as scratch:
        for name in saved:
            del os.environ[name]
        os.chdir(scratch)
        try:
            yield Path(scratch)
        finally:
            os.chdir(cwd)
            for name in [k for k in os.environ if k.startswith(_PREFIXES)]:
                del os.environ[name]
            os.environ.update(saved)


@contextlib.contextmanager
def patched(module, **values):
    """Replace module attributes for the duration of the block."""
    saved = {name: getattr(module, name) for name in values}
    for name, value in values.items():
        setattr(module, name, value)
    try:
        yield
    finally:
        for name, value in saved.items():
            setattr(module, name, value)


def corpus(root: Path, wav_name: str = FORMS["Y<id>"], on_disk=CLIPS, wavless=(), other_wavs=()):
    """Images, wavs, a segment csv and an ontology for the given clips, every wav named by
    ``wav_name``; the clips in ``wavless`` get an image and a csv row but no wav, and
    ``other_wavs`` are extra wav names. Returns the DataRoots of the corpus."""
    from alphawise.data.roots import DataRoots

    images, wavs = root / "img", root / "wav"
    images.mkdir(parents=True)
    wavs.mkdir()
    for name in other_wavs:
        (wavs / name).touch()
    rows = ["# header", "# header", "# YTID, start_seconds, end_seconds, positive_labels"]
    for clip, label in {**on_disk, **{clip: LABELS[0] for clip in wavless}}.items():
        (images / f"{clip}_30.000_40.000.jpg").touch()
        if clip not in wavless:
            (wavs / wav_name.format(clip)).touch()
        rows.append(f'{clip}, 30.000, 40.000, "{label}"')
    (root / "segments.csv").write_text("\n".join(rows) + "\n")
    (root / "ontology.json").write_text(
        json.dumps([{"id": label, "name": f"class {label[-1]}"} for label in LABELS])
    )
    return DataRoots(
        images=images, wavs=wavs, meta_csv=root / "segments.csv", ontology=root / "ontology.json"
    )


def class_clip(label: int, index: int) -> str:
    """The id of clip ``index`` of class ``label`` in a corpus of :func:`class_corpus`."""
    return f"L{label}c{index:08d}"


def class_corpus(root: Path, labels: int = 6, per_label: int = 4, extra=None):
    """A corpus with empty image and wav files: ``per_label`` clips of each of ``labels`` classes,
    one label per clip, plus the clips of ``extra``, {clip: [label ids]}. Returns its DataRoots."""
    from alphawise.data.roots import DataRoots

    images, wavs = root / "img", root / "wav"
    images.mkdir(parents=True)
    wavs.mkdir()
    clips = {
        class_clip(label, i): [f"/t/{label}"] for label in range(labels) for i in range(per_label)
    }
    clips.update(extra or {})
    rows = ["# header", "# header", "# YTID, start_seconds, end_seconds, positive_labels"]
    for name, label_ids in clips.items():
        (images / f"{name}_30.000_40.000.jpg").touch()
        (wavs / f"Y{name}.wav").touch()
        rows.append(f'{name}, 30.000, 40.000, "{",".join(label_ids)}"')
    (root / "segments.csv").write_text("\n".join(rows) + "\n")
    (root / "ontology.json").write_text(
        json.dumps([{"id": f"/t/{label}", "name": f"class {label}"} for label in range(labels)])
    )
    return DataRoots(
        images=images, wavs=wavs, meta_csv=root / "segments.csv", ontology=root / "ontology.json"
    )


def clip_ids(triples) -> list:
    """The clip id of every triple, read from its image name."""
    return [Path(image).name[:11] for image, _, _ in triples]


def corpus_overrides(roots, split: str = "train") -> dict:
    """The config overrides that point one split at a corpus of :func:`corpus`."""
    return {
        f"data.{split}.img_root": str(roots.images),
        f"data.{split}.wav_root": str(roots.wavs),
        f"data.{split}.meta_csv": str(roots.meta_csv),
        "data.ontology": str(roots.ontology),
    }


class NoData:
    """A phase's training set with no triplet, for runs whose data loader is stubbed."""

    exemplars = ()
    clips_found, clips_listed = 0, None
    label_to_name, phase_label_ids = {}, ()

    def __len__(self):
        return 0


def train(*argv):
    """Run the trainer's main with its data, backbone and loop stubbed. Returns one record per phase
    it trained ({"phase", "start", "wrote"}, the stub writing an empty file where the real loop
    writes its checkpoint) and its SystemExit, or None."""
    import alphawise.train.__main__ as trainer

    records = []

    def run_phase(
        model,
        loader,
        checkpoint_dir,
        config=None,
        method=None,
        sampler=None,
        *,
        phase,
        class_order="forward",
        resume_ckpt=None,
        log=None,
        device=None,
    ):
        written = Path(config.checkpoint_path(checkpoint_dir))
        written.touch()
        records.append({"phase": phase, "start": resume_ckpt, "wrote": written})
        return {"metrics": {}, "checkpoint": str(written)}

    stubs = {
        "run_phase": run_phase,
        "build_audioclip": lambda *a, **k: None,
        "phase_loader": lambda *a, **k: (NoData(), None, None),
    }
    with patched(trainer, **stubs), contextlib.redirect_stdout(io.StringIO()):
        try:
            trainer.main(list(argv))
        except SystemExit as stop:
            return records, stop
    return records, None


def load_module(path: Path):
    """A script of the experiments folder, imported from its file."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Resolved(Exception):
    """Raised by a stand-in once it holds what a script resolved, which ends the script there."""


def blend_stand_in(log):
    """A class in place of the blend that records its two endpoints and the expected count."""

    class Blend:
        def __init__(self, endpoint_un, endpoint_reg, *args, expected_count="not passed", **kwargs):
            log.append((endpoint_un, endpoint_reg, expected_count))
            raise Resolved

    return Blend


def until_resolved(call, *args):
    try:
        call(*args)
    except Resolved:
        pass


def blend_script_endpoints(name: str, config, phases) -> list:
    """(un endpoint, reg endpoint, expected count) per phase, as a script that builds the blend
    passes them to it: barrier, compute_cost, granularity or matched_updates. The script's own
    code runs up to that call, with its data and backbone replaced."""
    from alphawise.config import load

    script, log = load_module(SCRIPTS / f"{name}.py"), []
    blend = blend_stand_in(log)
    batch = (torch.zeros(1, 1), torch.zeros(1, 1), [""])
    with contextlib.redirect_stdout(io.StringIO()):
        if name == "granularity":
            cfg = load(config)
            with patched(script, TiedInterpolation=blend):
                for phase in phases:
                    until_resolved(script.fit_phase, cfg, phase, "tensor", Path("out"))
        elif name == "matched_updates":
            cfg = load(config)
            with patched(script, TensorWiseInterpolation=blend):
                for phase in phases:
                    until_resolved(script.fit_phase, cfg, phase, 840, Path("out"))
        elif name == "barrier":
            with patched(script, TensorWiseInterpolation=blend, cache_batches=lambda *a, **k: []):
                for phase in phases:
                    until_resolved(
                        script.main,
                        ["--config", str(config), "--phases", str(phase), "--out", "barrier.json"],
                    )
        elif name == "compute_cost":
            with patched(
                script,
                TensorWiseInterpolation=blend,
                cache_batches=lambda *a, **k: [batch],
                build_audioclip=lambda checkpoint: torch.nn.Identity(),
            ):
                for phase in phases:
                    until_resolved(
                        script.main,
                        ["--config", str(config), "--phase", str(phase), "--out", "cost.json"],
                    )
        else:
            raise ValueError(f"{name} does not build the blend")
    return log


def merge_script_endpoints(name: str, config, phases, *flags) -> list:
    """The checkpoints, in reading order, of a script that merges two state dicts:
    fisher_merge, magmax, task_arithmetic or ties_merge. The script's own main runs with the
    reading and the arithmetic replaced."""
    script, log = load_module(SCRIPTS / f"{name}.py"), []

    def record(checkpoint, *args):
        log.append(checkpoint)
        return {}

    def fisher(checkpoint, batches, device):
        log.append(checkpoint)
        return {"w": torch.ones(1)}, {"w": torch.ones(1)}

    if name == "fisher_merge":
        stand_ins = {"diagonal_fisher": fisher, "cache_batches": lambda *a, **k: []}
    else:
        stand_ins = {"load_state_dict": record, "load_bootstrap": lambda cfg: {}}
        if name == "ties_merge":
            stand_ins["ties"] = lambda *a, **k: {}
    with patched(script, **stand_ins), contextlib.redirect_stdout(io.StringIO()):
        script.main(
            [
                "--config",
                str(config),
                "--out-dir",
                f"merged/{name}",
                "--overwrite",
                "--phases",
                ",".join(str(phase) for phase in phases),
                *flags,
            ]
        )
    return log


def endpoint_script_main(name: str, config, phases, *flags) -> None:
    """Run the main of one script of :data:`ENDPOINT_SCRIPTS` on ``phases`` until it would
    read its first endpoint, where :class:`Resolved` ends it. A stop of its checks of the
    endpoints comes before that."""
    script = load_module(SCRIPTS / f"{name}.py")

    def resolved(*args, **kwargs):
        raise Resolved

    stand_ins = {
        "endpoint_path": resolved,
        "fit_phase": resolved,
        "load_bootstrap": lambda cfg: {},
        "cache_batches": lambda *a, **k: [],
    }
    stand_ins = {attr: value for attr, value in stand_ins.items() if hasattr(script, attr)}
    listed = ",".join(str(phase) for phase in phases)
    asked = ("--phase", listed) if name == "compute_cost" else ("--phases", listed)
    with patched(script, **stand_ins), contextlib.redirect_stdout(io.StringIO()):
        script.main(["--config", str(config), *ENDPOINT_SCRIPTS[name], *asked, *flags])


def pairings() -> list:
    """The fusion configs that name two endpoints; the others are overlays on one of them."""
    from alphawise.config import load

    configs = [path for folder in FUSION_FOLDERS for path in sorted(folder.glob("*.yaml"))]
    return [path for path in configs if load(path, env={}).get("fusion.source.un.root") is not None]


def decomposition_files(script, config, class_order: str, method: str, phases) -> list:
    """The coefficient files alpha_decomposition.py reads for one registry entry; ``script``
    is the module, loaded once for many entries."""
    read = []

    def learned_alphas(path):
        read.append(path)
        return {"w": 0.5}

    measures = {"groups": 1, "between_fraction": 0.0, "within_std": 0.0, "median_within_range": 0.0}
    with (
        patched(script, learned_alphas=learned_alphas, decompose=lambda alpha, group: measures),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        script.main(
            [
                "--config",
                str(config),
                "--method",
                method,
                "--class-order",
                class_order,
                "--phases",
                ",".join(str(phase) for phase in phases),
            ]
        )
    return read


def profile_module():
    """alphawise.analysis.alpha_profile, or None without matplotlib, which only the figure
    renderers need and a base install does not have (the figures extra)."""
    try:
        import alphawise.analysis.alpha_profile as alpha_profile
    except ImportError:
        return None
    return alpha_profile


def profile_files(config, class_order: str, pairs, phases) -> tuple:
    """The coefficient files the coefficient profile reads in its registry mode, pair by pair
    and phase by phase, and the (title, phases) of every column it builds from them. Run in
    a scratch directory: the phase list goes in through an overlay written there. Needs
    :func:`profile_module`."""
    alpha_profile = profile_module()
    read, columns = [], []

    def read_alphas(path, expected_count=None):
        read.append(path)
        return {}

    def profile_from_alphas(method, phases, per_phase_alphas):
        columns.append((method, tuple(phases)))

    overlay = Path("profile.yaml")
    overlay.write_text(
        f"includes: ['{config}']\nartifact: {{profile: {{phases: {list(phases)}}}}}\n"
    )
    stand_ins = {
        "read_alphas": read_alphas,
        "_profile_from_alphas": profile_from_alphas,
        "plot_alpha_type_depth": lambda *a, **k: [],
        "write_coefficients_csv": lambda *a, **k: "csv",
    }
    with patched(alpha_profile, **stand_ins), contextlib.redirect_stdout(io.StringIO()):
        alpha_profile.main(
            [
                "--config",
                str(overlay),
                "--class-order",
                class_order,
                "--pairs",
                ",".join(pairs),
                "--out-dir",
                "profile",
            ]
        )
    return read, columns


def raises(error, call, *needles) -> str:
    """Run ``call``, require ``error`` whose message holds every needle, return the message."""
    try:
        call()
    except error as stop:
        message = str(stop)
        assert all(needle in message for needle in needles), (needles, message)
        return message
    raise AssertionError(f"expected {error.__name__} containing {needles}")


def fuse(*argv):
    """Run the fit's main. Returns {phase: (un endpoint read, reg endpoint read, fused written)}."""
    import alphawise.fusion.fit as fit

    endpoints, written = [], {}
    real_fit_phase = fit.fit_phase

    class Endpoints:
        """Stands in for TensorWiseInterpolation and records the two checkpoints it is given."""

        def __init__(self, endpoint_un, endpoint_reg, **kwargs):
            endpoints.append((Path(endpoint_un), Path(endpoint_reg)))
            self.beta = torch.nn.ParameterDict()

        def eval(self):
            return self

        def materialize(self):
            return {}

        def alphas(self):
            return {}

        def alpha_report(self):
            return {}

    def fit_phase(cfg, phase, out_dir, **kwargs):
        fused = real_fit_phase(cfg, phase, out_dir, **kwargs)
        written[phase] = Path(fused)
        return fused

    with (
        patched(fit, fit_phase=fit_phase, TensorWiseInterpolation=Endpoints),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        fit.main([*argv, *NO_DATA])
    return {phase: (*endpoints[i], written[phase]) for i, phase in enumerate(sorted(written))}


def trace(train_args=(), fit_args=(), paper_pins=True):
    """The README chain, run through the commands' own code: (step, reader, read, writer, wrote,
    equal) per pair. ``train_args`` and ``fit_args`` are added to every training and fit
    command; ``paper_pins`` also checks the paths that artifacts of the paper fix by name.

    Nothing is trained, fitted or evaluated. ``python -m alphawise.train`` and
    ``python -m alphawise.fusion.fit`` run their real ``main``, with only the expensive calls
    replaced (:func:`train`, :func:`fuse`), so every writer path is a file the commands created
    and every reader path comes from the code that reads it (the trainer's start of a phase,
    the fit's endpoints, the evaluation registry). The commands run in an empty temporary
    directory that stands in for the repository root, with every ALPHAWISE_* and AUDIOSET_*
    variable removed, so the default configuration applies. The reverse class order is traced
    up to the trajectories the reverse N+EWC fit reads.
    """
    from alphawise.config import load
    from alphawise.eval.runner import registry_entry, resolve_checkpoint

    rows = []

    def check(step, reader, read, writer, wrote):
        read = Path(read) if read is not None else None
        wrote = Path(wrote) if wrote is not None else None
        rows.append((step, reader, read, writer, wrote, read is not None and read == wrote))

    with repository_stand_in():
        registry = load(REGISTRY)
        boots, trajectories = {}, {}
        for order in ("forward", "reverse"):
            records, stop = train("--method", "bootstrap", "--class-order", order, *train_args)
            if not records:
                check(f"train bootstrap {order}", "main", None, f"stopped: {stop}", None)
                continue
            boots[order] = records[0]["wrote"]
            check(
                f"evaluate bootstrap {order} (FWT baseline)",
                "registry_entry",
                resolve_checkpoint(registry_entry(registry, "bootstrap", order), 0),
                "train bootstrap",
                boots[order],
            )
            for method in ("normal", "ewc"):
                records, stop = train("--method", method, "--class-order", order, *train_args)
                if len(records) != 7:
                    check(f"train {method} {order}", "main", None, f"stopped: {stop}", None)
                    continue
                wrote = trajectories[(method, order)] = {r["phase"]: r["wrote"] for r in records}
                check(
                    f"train {method} {order}, phase 1 start",
                    "start_checkpoint",
                    records[0]["start"],
                    "train bootstrap",
                    boots[order],
                )
                for previous, current in zip(records, records[1:]):
                    check(
                        f"train {method} {order}, phase {current['phase']} start",
                        "main",
                        current["start"],
                        f"phase {previous['phase']}",
                        previous["wrote"],
                    )
                for p in range(2, 8):
                    # The trajectory is complete, so a run that resumes at phase p replaces
                    # the checkpoints of phases p to 7 and has to say so.
                    resumed, stop = train(
                        "--method",
                        method,
                        "--class-order",
                        order,
                        "--phases",
                        ",".join(str(q) for q in range(p, 8)),
                        "--overwrite",
                        *train_args,
                    )
                    check(
                        f"train {method} {order} --phases {p}..7, start",
                        "start_checkpoint",
                        resumed[0]["start"] if resumed else None,
                        f"phase {p - 1}" + (f" (stopped: {stop})" if stop else ""),
                        wrote[p - 1],
                    )
                entry = registry_entry(registry, method, order)
                for p in entry.phases:
                    check(
                        f"evaluate {method} {order}, phase {p}",
                        "registry_entry",
                        resolve_checkpoint(entry, p),
                        f"train {method} phase {p}",
                        wrote[p],
                    )
        if paper_pins:
            audio = yaml.safe_load((REPO / "configs/continual_audio_urbansound8k.yaml").read_text())
            check(
                "UrbanSound8K init_checkpoint",
                "continual_audio config",
                audio["init_checkpoint"],
                "train bootstrap forward",
                boots.get("forward"),
            )

        for config, out_dir, order, label in (
            (FIT_CONFIG, FIT_OUT_DIR, "forward", "fit N+EWC"),
            (REVERSE_FIT, "reverse_fit", "reverse", "fit N+EWC reverse"),
        ):
            source = load(config)["fusion.source"]
            if (source["un"]["method"], source["reg"]["method"]) != ("normal", "ewc"):
                raise AssertionError(f"{label} does not pair normal with ewc")
            if load(config)["continual.class_order"] != order:
                raise AssertionError(f"{label} fits under the wrong class order")
            fused = fuse("--config", str(config), "--out-dir", out_dir, *fit_args)
            for p, (un, reg, _) in fused.items():
                for slot, method, read in (("un", "normal", un), ("reg", "ewc", reg)):
                    check(
                        f"{label}, {slot} endpoint, phase {p}",
                        "fit.endpoint_path",
                        read,
                        f"train {method} {order} phase {p}",
                        trajectories.get((method, order), {}).get(p),
                    )
            if order == "forward":
                entry = registry_entry(registry, "alphawise_n_ewc", "forward")
                for p, (_, _, wrote) in fused.items():
                    check(
                        f"evaluate alphawise_n_ewc, phase {p}",
                        "registry_entry",
                        resolve_checkpoint(entry, p),
                        f"fit --out-dir phase {p}",
                        wrote,
                    )
    return rows


def print_trace(rows, verbose: bool) -> int:
    """Print every mismatched pair, or every pair when ``verbose``; return the mismatch count."""
    for step, reader, read, writer, wrote, equal in rows:
        if not equal or verbose:
            print(
                f"{'OK' if equal else 'MISMATCH':8} {step}\n         read  {read}  ({reader})\n"
                f"         wrote {wrote}  ({writer})"
            )
    return sum(not row[-1] for row in rows)


class ToyAudioCLIP(torch.nn.Module):
    """One tensor in every branch of the shipped backbone's naming, and its call signature."""

    def __init__(self):
        super().__init__()
        self.visual = torch.nn.Linear(2, 2, bias=False)
        self.audio = torch.nn.Linear(2, 2, bias=False)
        self.token_embedding = torch.nn.Linear(2, 2, bias=False)
        self.logit_scale = torch.nn.Parameter(torch.zeros(()))
        self.register_buffer("window", torch.ones(2))

    def forward(self, audio=None, image=None, text=None, batch_indices=None):
        return (audio, image, text, batch_indices), self.audio(audio).sum()


def build_toy(checkpoint=None):
    model = ToyAudioCLIP()
    if checkpoint is not None:
        model.load_state_dict(torch.load(checkpoint))
    return model


def toy_checkpoints(scratch):
    paths = []
    for seed in (1, 2):
        generator = torch.Generator().manual_seed(seed)
        state = {
            name: torch.randn(value.shape, generator=generator)
            for name, value in ToyAudioCLIP().state_dict().items()
        }
        paths.append(Path(scratch) / f"endpoint_{seed}.pth")
        torch.save(state, paths[-1])
    return paths


class Recorder(torch.nn.Module):
    """Stands in for the blend: one logit, and a record of what it was built and called with."""

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.args, self.kwargs, self.calls = args, kwargs, []
        self.beta = torch.nn.ParameterDict({"w": torch.nn.Parameter(torch.zeros(()))})
        self.device = torch.device("cpu")
        # Two different endpoints, which a fit compares before it reads its data.
        self.base = torch.nn.Linear(1, 1)
        self.state_dict_reg = self.base.state_dict()
        self.state_dict_un = {name: value + 1 for name, value in self.state_dict_reg.items()}

    def forward(self, audio, image, text, indices):
        self.calls.append((audio is not None, image is not None, text is not None, len(indices)))
        return None, (self.beta["w"] - 1.0) ** 2 * torch.ones(2)

    def alphas(self):
        return {"w": torch.sigmoid(self.beta["w"])}

    def materialize(self):
        return {"w": torch.zeros(1)}

    def alpha_report(self):
        return {"all": {"count": 1}}


class LoaderSpy:
    made = []

    def __init__(self, dataset, **kwargs):
        self.dataset, self.kwargs = dataset, kwargs
        LoaderSpy.made.append(self)

    def __iter__(self):
        return iter(())


class FitterSpy:
    made = []

    def __init__(self, model, **kwargs):
        self.model, self.kwargs, self.ran = model, kwargs, None
        FitterSpy.made.append(self)

    def run(self, loader, epochs):
        self.ran = (loader, epochs)
        return [0.0] * epochs


def quiet(call, *args, **kwargs):
    """Run ``call`` with its printed lines captured. Returns (its result, the printed text)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        result = call(*args, **kwargs)
    return result, out.getvalue()


def weights(path) -> dict:
    """The state dict of a checkpoint file, bare or under ``model_state_dict``."""
    blob = torch.load(path, map_location="cpu", weights_only=True)
    return blob.get("model_state_dict", blob)


def same(a, b) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def urbansound_like(root: Path, classes, folds=range(1, 11), takes=2, wavs=True) -> Path:
    """Write a corpus in the UrbanSound8K layout, with ``takes`` clips of every class in every
    fold and an empty file for each wav, and return ``root``, the data root of the audio
    benchmark. Without ``wavs`` only the metadata file is written."""
    base = root / "urbansound8k/UrbanSound8K"
    meta = base / "metadata"
    meta.mkdir(parents=True)
    rows = ["slice_file_name,fsID,start,end,salience,fold,classID,class"]
    for index, name in enumerate(classes):
        for fold in folds:
            for take in range(takes):
                rows.append(f"{index}-{fold}-{take}.wav,{index},0,1,1,{fold},{index},{name}")
                if wavs:
                    folder = base / f"audio/fold{fold}"
                    folder.mkdir(parents=True, exist_ok=True)
                    (folder / f"{index}-{fold}-{take}.wav").touch()
    (meta / "UrbanSound8K.csv").write_text("\n".join(rows) + "\n")
    return root


def toy_tokenize(texts, context_length: int = 77):
    """Token ids in CLIP's layout without its vocabulary file, which is an asset: start of
    text, one id per word, end of text as the highest id, zeros after it."""
    rows = torch.zeros(len(texts), context_length, dtype=torch.long)
    for row, text in zip(rows, texts):
        ids = [49406] + [1 + zlib.crc32(word.encode()) % 49000 for word in text.split()] + [49407]
        row[: len(ids)] = torch.tensor(ids)
    return rows


def toy_tokenizer(test):
    """Run a test with the tokenizer behind the zero-shot head of the image benchmark replaced
    by :func:`toy_tokenize`, so that the test passes in a clone whose assets are not fetched."""

    @functools.wraps(test)
    def run():
        import alphawise.continual_cls.model as image_model

        with patched(image_model, tokenize=toy_tokenize):
            return test()

    return run


class ToyBackbone(torch.nn.Module):
    """The backbone's call signature on two linear maps, returning a batch-mean loss.

    ``offset`` enters the loss with a constant slope of 1e3, so its squared gradient summed
    over the batches and divided by the batch size of :func:`toy_loader` exceeds a Fisher cap
    of 1e4.
    """

    embed_dim = 3

    def __init__(self):
        super().__init__()
        generator = torch.Generator().manual_seed(0)
        self.audio_proj = torch.nn.Parameter(torch.randn(4, 3, generator=generator))
        self.image_proj = torch.nn.Parameter(torch.randn(4, 3, generator=generator))
        self.offset = torch.nn.Parameter(torch.zeros(()))
        self.modes = []

    def forward(self, audio=None, image=None, text=None, batch_indices=None):
        self.modes.append(self.training)
        audio = F.normalize(audio @ self.audio_proj, dim=-1)
        image = F.normalize(image @ self.image_proj, dim=-1)
        logits = 5.0 * audio @ image.T
        loss = F.cross_entropy(logits, batch_indices) + 1e3 * self.offset
        return ((audio, image, None), (logits, None, None)), loss


#: Per-rank batch size of the toy loaders. It differs from fisher_batches (64) and from the
#: number of batches of a short loader (5), so each candidate Fisher divisor gives other values.
BATCH = 4


def toy_loader(batches):
    """A loader of ``batches`` full batches of BATCH triplets, plus a dropped remainder."""
    from alphawise.data.audioset import collate_batch

    generator = torch.Generator().manual_seed(1)
    rows = [
        (torch.randn(4, generator=generator), torch.randn(4, generator=generator), "label")
        for _ in range(batches * BATCH + BATCH - 1)
    ]
    return DataLoader(
        rows, batch_size=BATCH, shuffle=False, drop_last=True, collate_fn=collate_batch
    )


def context(model, loader=None, phase=2, checkpoint_dir="."):
    from alphawise.train.methods.base import PhaseContext

    return PhaseContext(
        config=None,
        model=model,
        train_loader=loader,
        device="cpu",
        checkpoint_dir=checkpoint_dir,
        phase=phase,
    )
