"""The checkpoint files the commands resolve, as path strings, against a stored list.

For every entry of the checkpoint registry, both class orders and phases 0 to 7: the checkpoint
the evaluation runner reads and the coefficient file the variance decomposition reads. For every
fusion config that names two endpoints: the files the fit reads at each phase, the endpoints
each of the eight experiment scripts reads, and the count of the shipped backbone that the four
scripts building the blend pass on. For the three main pairings: the coefficient files of the
coefficient profile, where matplotlib is installed.

Every command runs its own code with the expensive calls replaced (tests/support.py), in an
empty directory that stands in for the repository root with every ALPHAWISE_* and AUDIOSET_*
variable removed, so nothing is trained, fitted or evaluated and every path is repository
relative. The stored list is tests/paper/resolved_paths.txt; --write stores the present one,
after a deliberate change of the registry, of a fusion config or of the checkpoint layout.

    python tests/paper/test_resolved_paths.py      (or: python -m pytest tests)
    python tests/paper/test_resolved_paths.py --write
"""

import contextlib
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import alphawise.eval.runner as runner  # noqa: E402
from alphawise.analysis.coefficients import ALPHAS_FILE  # noqa: E402
from alphawise.config import load  # noqa: E402
from alphawise.naming import FUSION_PAIRS, METHOD_LABELS  # noqa: E402
from support import (  # noqa: E402
    REPO,
    SCRIPTS,
    blend_script_endpoints,
    decomposition_files,
    fuse,
    load_module,
    merge_script_endpoints,
    pairings,
    patched,
    profile_files,
    profile_module,
    repository_stand_in,
)

#: The registry of the experiments folder, which loads configs/checkpoints/registry_840.yaml.
REGISTRY = SCRIPTS / "configs/registry.yaml"
STORED = Path(__file__).with_name("resolved_paths.txt")
PHASES = tuple(range(8))
ORDERS = ("forward", "reverse")
PROFILE = "alpha_profile"


def touch_registry_files(cfg) -> None:
    """Every checkpoint the registry names and a coefficient file beside it, as empty files,
    so each entry resolves at each phase; an entry with a null filename gets two epoch files
    and must take the higher."""
    for entries in cfg["checkpoints.registry"].values():
        for entry in entries.values():
            names = (
                [entry["filename"]]
                if entry["filename"] is not None
                else ["model_weights_epoch_9.pth", "model_weights_epoch_30.pth"]
            )
            names.append(ALPHAS_FILE)
            for phase in PHASES:
                folder = Path(entry["root"]) / f"phase_{phase}"
                folder.mkdir(parents=True, exist_ok=True)
                for name in names:
                    (folder / name).touch()


def runner_rows(order, methods):
    """The checkpoint the evaluation runner reads for every method and phase."""
    rows = []

    def evaluate_entry(entry, method, datasets, train_phases, settings, device, seen_only=False):
        rows.extend(
            f"runner\t{order} {method} phase {phase}\t{runner.resolve_checkpoint(entry, phase)}"
            for phase in train_phases
        )
        return []

    with (
        patched(runner, phase_datasets=lambda *a, **k: {}, evaluate_entry=evaluate_entry),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        runner.main(
            [
                "--config",
                str(REGISTRY),
                "--class-order",
                order,
                "--out",
                "curves.csv",
                "--overwrite",
                "--phases",
                ",".join(str(phase) for phase in PHASES),
                *(arg for method in methods for arg in ("--method", method)),
            ]
        )
    return rows


def fit_rows(config):
    """The two endpoints python -m alphawise.fusion.fit reads at every phase."""
    label = config.relative_to(REPO)
    fused = fuse(
        "--config",
        str(config),
        "--out-dir",
        f"fused/{config.stem}",
        "--phases",
        ",".join(str(phase) for phase in PHASES),
    )
    return [
        f"fit\t{label} phase {phase} {role}\t{path}"
        for phase, (un, reg, _) in fused.items()
        for role, path in (("un", un), ("reg", reg))
    ]


def script_rows(config):
    """The endpoints each experiment script reads for one pairing, and the expected count of
    the scripts that build the blend."""
    label, rows = config.relative_to(REPO), []
    for name in ("barrier", "compute_cost", "granularity", "matched_updates"):
        log = blend_script_endpoints(name, config, PHASES)
        for phase, (un, reg, count) in zip(PHASES, log, strict=True):
            rows += [
                f"{name}\t{label} phase {phase} un\t{un}",
                f"{name}\t{label} phase {phase} reg\t{reg}",
                f"{name}\t{label} phase {phase} expected count\t{count}",
            ]
    for name in ("fisher_merge", "magmax", "task_arithmetic", "ties_merge"):
        log = merge_script_endpoints(name, config, PHASES)
        pairs = zip(PHASES, log[0::2], log[1::2], strict=True)
        rows += [
            f"{name}\t{label} phase {phase} {role}\t{path}"
            for phase, un, reg in pairs
            for role, path in (("un", un), ("reg", reg))
        ]
    # MagMax on the plastic trajectory reads the un endpoint of every task phase once.
    trajectory = merge_script_endpoints("magmax", config, PHASES, "--trajectory")
    rows += [
        f"magmax --trajectory\t{label} phase {phase} un\t{path}"
        for phase, path in zip(PHASES[1:], trajectory, strict=True)
    ]
    return rows


def resolved_paths():
    """Every row of the list: command, what it resolves, and the path string. Without
    matplotlib the rows of the coefficient profile are left out."""
    rows = []
    with repository_stand_in():
        registry = load(REGISTRY)
        touch_registry_files(registry)
        decomposition = load_module(SCRIPTS / "alpha_decomposition.py")
        for order in ORDERS:
            methods = sorted(registry["checkpoints.registry"][order])
            rows += runner_rows(order, methods)
            for method in methods:
                files = decomposition_files(decomposition, REGISTRY, order, method, PHASES)
                rows += [
                    f"alpha_decomposition\t{order} {method} phase {phase}\t{path}"
                    for phase, path in zip(PHASES, files, strict=True)
                ]
            if profile_module() is None:
                continue
            pairs = [pair for pair, method in FUSION_PAIRS.items() if method in methods]
            keys = [(pair, phase) for pair in pairs for phase in PHASES]
            files, columns = profile_files(REGISTRY, order, pairs, PHASES)
            # Each column of the figure carries the display label of its fused method.
            assert columns == [(METHOD_LABELS[FUSION_PAIRS[pair]], PHASES) for pair in pairs]
            rows += [
                f"{PROFILE}\t{order} {pair} phase {phase}\t{path}"
                for (pair, phase), path in zip(keys, files, strict=True)
            ]
        for config in pairings():
            rows += fit_rows(config)
            rows += script_rows(config)
    return rows


def stored_rows():
    """The stored list, without the rows of the coefficient profile where they cannot be
    computed."""
    rows = STORED.read_text().splitlines()
    if profile_module() is None:
        rows = [row for row in rows if not row.startswith(f"{PROFILE}\t")]
    return rows


def differences(rows, stored):
    """Rows that are not in the stored list, and stored rows that are gone."""
    return sorted(set(rows) - set(stored)), sorted(set(stored) - set(rows))


def test_resolved_paths():
    rows, stored = resolved_paths(), stored_rows()
    new, gone = differences(rows, stored)
    assert not new and not gone and len(rows) == len(stored), (new[:5], gone[:5])


if __name__ == "__main__":
    rows = resolved_paths()
    if "--write" in sys.argv[1:]:
        if profile_module() is None:
            raise SystemExit("--write needs matplotlib, for the rows of the coefficient profile")
        STORED.write_text("".join(f"{row}\n" for row in rows))
        print(f"wrote {len(rows)} rows to {STORED}")
        raise SystemExit(0)
    stored = stored_rows()
    if profile_module() is None:
        print("the rows of the coefficient profile are skipped: matplotlib is not installed")
    new, gone = differences(rows, stored)
    for mark, changed in (("not in the stored list", new), ("gone from it", gone)):
        for row in changed:
            print(f"MISMATCH ({mark}) {row}")
    print(
        f"{len(rows) - len(new)} of {len(rows)} resolved paths equal the stored list "
        f"({len(stored)} rows)"
    )
    raise SystemExit(1 if new or gone or len(rows) != len(stored) else 0)
