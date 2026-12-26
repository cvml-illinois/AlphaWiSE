"""Resolution of on-disk locations, so no module hardcodes an absolute path.

Every location is resolved in the same order: explicit argument, then environment
variable, then a repository-relative default. Nothing here may contain a machine- or
site-specific path, since this file ships with the release.
"""

import os
import re
from pathlib import Path
from typing import Iterable, Optional

from ..config import Config, ConfigStop
from ..naming import BOOTSTRAP_PHASE
from .checks import FileNotFoundStop, KeyStop, ValueStop

_REPO_ROOT = Path(__file__).resolve().parents[2]

_EPOCH_PATTERN = re.compile(r"model_weights_epoch_(\d+)\.pth$")


def _from_env(var: str, default: Path) -> Path:
    value = os.environ.get(var)
    return Path(value).expanduser() if value else default


def assets_dir() -> Path:
    """Return the directory of the pretrained backbone weights and the BPE vocabulary (see
    scripts/fetch_assets.py)."""
    return _from_env("ALPHAWISE_ASSETS", _REPO_ROOT / "assets")


def asset(name: str) -> Path:
    """Resolve one asset, failing with the fetch instruction rather than a load error."""
    path = assets_dir() / name
    if not path.is_file():
        raise FileNotFoundStop(
            f"missing asset {name!r} at {path}. Run `python scripts/fetch_assets.py`, "
            f"or point ALPHAWISE_ASSETS at a directory that already holds it."
        )
    return path


def epoch_checkpoints(phase_dir: Path) -> list:
    """Return ``(N, file)`` for every ``model_weights_epoch_<N>.pth`` under ``phase_dir``, in the
    order in which the directory lists them."""
    found = []
    if phase_dir.is_dir():
        for path in phase_dir.iterdir():
            match = _EPOCH_PATTERN.search(path.name)
            if match:
                found.append((int(match.group(1)), path))
    return found


def highest_epoch_checkpoint(phase_dir: Path) -> Optional[Path]:
    """Return the highest-numbered ``model_weights_epoch_<N>.pth`` under ``phase_dir``, or None.

    The epoch count is a training setting, so "the phase's checkpoint" means the last
    epoch present, not a fixed filename.
    """
    found = epoch_checkpoints(phase_dir)
    return max(found, key=lambda numbered: numbered[0])[1] if found else None


def phase_dir(root: str | Path, phase: int) -> Path:
    """Return the subdirectory of a run directory that holds one phase's checkpoint.

    This function is the single definition of the per-phase layout. Training writes through it,
    and the bootstrap lookup, the continuation of a run, and the coefficient fit read through it.
    """
    return Path(root) / f"phase_{phase}"


def bootstrap_checkpoint(directory: Path) -> Optional[Path]:
    """Return the checkpoint of a bootstrap folder, ``phase_0/`` of a run, or None if it has none.

    The checkpoint is a plain ``model_weights.pth`` or, without one, the highest
    ``model_weights_epoch_<N>.pth``. When the folder holds both, the plain file is returned. The
    trainer starts phase 1 from this file, and a registry entry with a null filename evaluates
    it, so both read the same file.
    """
    plain = directory / "model_weights.pth"
    return plain if plain.is_file() else highest_epoch_checkpoint(directory)


def _phase_file(path: str | Path, phase: int) -> Path:
    """Return the path template ``path`` with ``{phase}`` replaced by the phase number."""
    return Path(str(path).replace("{phase}", str(phase)))


def checkpoint_dir(
    root: Optional[str | Path], phase: int, path: Optional[str | Path] = None
) -> Path:
    """Return the folder that holds one phase's checkpoint of a run, without reading the file
    system. The folder is that of the template ``path`` when the run declares one, and
    ``<root>/phase_<phase>`` otherwise."""
    # Without a template there is a root, since check_location refuses a run that declares neither.
    return _phase_file(path, phase).parent if path is not None else phase_dir(root, phase)  # type: ignore[arg-type]


def phase_checkpoint(
    root: Optional[str | Path],
    phase: int,
    filename: Optional[str] = None,
    path: Optional[str | Path] = None,
) -> Optional[Path]:
    """Return one phase's checkpoint of a run, or None when ``filename`` is None and none is found.

    ``path`` is a template in which ``{phase}`` stands for the phase number. It supports a run
    stored in a custom layout and takes precedence over ``root`` and ``filename``. Otherwise the
    file is ``<root>/phase_<phase>/<filename>``. When ``filename`` is None, the file is the
    highest ``model_weights_epoch_<N>.pth`` there, or at phase 0 the file of
    :func:`bootstrap_checkpoint`. The file system is read only when ``filename`` is None.
    """
    if path is not None:
        return _phase_file(path, phase)
    # Without a template there is a root, since check_location refuses a run that declares neither.
    directory = phase_dir(root, phase)  # type: ignore[arg-type]
    if filename is not None:
        return directory / filename
    if phase == BOOTSTRAP_PHASE:
        return bootstrap_checkpoint(directory)
    return highest_epoch_checkpoint(directory)


def check_location(root: Optional[str | Path], path: Optional[str | Path], key: str) -> None:
    """Raise a ``ValueStop`` if the run declared at the config key ``key``, a fusion endpoint or a
    registry entry, names neither a run directory nor a path template."""
    if root is None and path is None:
        raise ValueStop(
            f"{key} declares neither root nor path. Set {key}.root to the run directory that "
            f"holds phase_<p>/, or {key}.path to a template in which {{phase}} stands for the "
            f"phase number."
        )


def registry_row(cfg: Config, method: str, class_order: str) -> tuple:
    """Return the config key and the declaration of one method's run in ``checkpoints.registry``.

    This function is the only place where a method name becomes a location on the file system,
    and it never reads the file system, because an entry may name a run that has not been
    trained yet. An unknown class order or method raises a ``KeyStop`` that lists what the config
    offers. An entry that is not a mapping, or that names neither ``root`` nor ``path``, raises a
    ``ValueStop``.
    """
    if "checkpoints.registry" not in cfg:
        raise ConfigStop(
            "the configuration has no checkpoints.registry, which "
            "checkpoints/registry_840.yaml declares. Pass --config "
            "checkpoints/registry_840.yaml."
        )
    registry = cfg["checkpoints.registry"]
    if class_order not in registry:
        raise KeyStop(
            f"checkpoints.registry has no class order {class_order!r}. It holds "
            f"{', '.join(sorted(registry))}. Use one of them."
        )
    entries = registry[class_order]
    if method not in entries:
        raise KeyStop(
            f"checkpoints.registry.{class_order} has no method {method!r}. It holds "
            f"{', '.join(sorted(entries))}. Use one of them, or declare the run of {method!r} "
            f"under checkpoints.registry.{class_order}."
        )
    key = f"checkpoints.registry.{class_order}.{method}"
    entry = entries[method]
    if not isinstance(entry, dict):
        raise ValueStop(
            f"{key} is {entry!r}, but a registry entry is a mapping. Declare the run with "
            f"{key}.path, the template of its checkpoint files, and {key}.phases, the list of "
            f"its phases, for example [1, 2, 3]."
        )
    check_location(entry.get("root"), entry.get("path"), key)
    return key, entry


def check_phase_requests(phases: Iterable[int], num_phases: int, asked_by: str) -> None:
    """Raise a ``ValueStop`` if a requested phase is not one of the ``continual.num_phases`` phases.

    ``asked_by`` names the setting that requested the phases, a config key or a command-line
    option, so the message names both settings that disagree.
    """
    beyond = [phase for phase in phases if not 0 <= phase < num_phases]
    if beyond:
        raise ValueStop(
            f"{asked_by} asks for phase {', '.join(str(phase) for phase in beyond)}, but "
            f"continual.num_phases is {num_phases}, so the phases are 0 to {num_phases - 1}. "
            f"Narrow {asked_by}, or set continual.num_phases to the number of phases, phase 0 "
            f"included."
        )


def check_phase_template(path: Optional[str | Path], phases: Iterable[int], key: str) -> None:
    """Raise a ``ValueStop`` if ``path``, the template of the config key ``key``, names one file
    for several phases."""
    requested = sorted(set(phases))
    if path is not None and "{phase}" not in str(path) and len(requested) > 1:
        raise ValueStop(
            f"{key} is {str(path)!r}, one file for the phases {requested}; write {{phase}} "
            f"where the phase number goes, or read one phase at a time"
        )


def bootstrap_dir(cfg: Config, class_order: str) -> Path:
    """Return the run directory of one class order's shared bootstrap, which holds ``phase_0/``."""
    return Path(cfg["paths.bootstrap_root"]) / class_order


def trajectory_dir(cfg: Config, method: str, class_order: str) -> Path:
    """Return the run directory to which training writes one method's trajectory. It holds
    ``phase_<p>/`` for every trained phase."""
    return Path(cfg["paths.checkpoint_root"]) / f"{method}_{class_order}"


def resolve_bootstrap(cfg: Config, class_order: str) -> Optional[Path]:
    """Return the shared phase-0 checkpoint that one class order's trajectories start from, or None.

    Resolution order: the path that the config declares at ``checkpoints.bootstrap.<class_order>``,
    then the ``phase_0/`` directory of :func:`bootstrap_dir`, where
    ``python -m alphawise.train --method bootstrap`` writes the checkpoint. That directory is read
    by :func:`bootstrap_checkpoint`, which returns a plain ``model_weights.pth`` or, without one,
    the highest ``model_weights_epoch_<N>.pth``.

    A declared bootstrap that is missing on disk raises an error instead of falling back to the
    pretrained backbone. Training phase 1 from the pretrained backbone is not the protocol of the
    paper, where every method shares one bootstrap, and it changes every FWT number downstream.
    None is returned only when no bootstrap is declared and none is on disk, which the caller
    must report.
    """
    declared = cfg.get(f"checkpoints.bootstrap.{class_order}")
    if declared:
        path = Path(declared)
        if not path.is_file():
            raise FileNotFoundStop(
                f"the config declares the shared phase-0 bootstrap at {path} and it is "
                f"missing. Every trajectory must start from that bootstrap; remove "
                f"checkpoints.bootstrap.{class_order} only to deliberately train from "
                f"the pretrained backbone, which is not the protocol of the paper."
            )
        return path
    return bootstrap_checkpoint(phase_dir(bootstrap_dir(cfg, class_order), BOOTSTRAP_PHASE))
