"""Where the AudioSet corpus is stored, which of its clips the train split keeps, and which
classes each phase holds when the configuration names them.

The locations come from a resolved config document, whose ``data`` block reads the
``AUDIOSET_*`` variables and falls back to a layout under the data root (see
`configs/base.yaml`). No site-specific path is ever written down here.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from ..config import Config, config_dir
from ..utils.checks import ValueStop, check_file

SPLITS = ("train", "eval")


def _check_split(split: str) -> None:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")


def _config_file(value: Optional[str | os.PathLike[str]]) -> Optional[Path]:
    """Return the path of a file named by the configuration, such as ``data.train_clips``, or None.

    A relative path is read under the configs directory, where the shipped lists are, so
    it names the same file from any working directory and in an installed copy.
    """
    if value is None:
        return None
    path = Path(value).expanduser()
    return path if path.is_absolute() else config_dir() / path


def read_listed_file(path: str | os.PathLike[str], what: str, key: str) -> str:
    """Return the text of ``path``, the file that the configuration key ``key`` names as ``what``,
    or raise a ``FileNotFoundStop`` if it does not exist and a ``ValueStop`` if it is not a text
    file. A relative path of the configuration is read under the configs folder, so the path in
    the message is the one that was looked for."""
    listing = check_file(
        path,
        f"{what} that {key} names",
        f"Set {key} to the path of a file that exists. A relative path is read "
        f"under the configs folder.",
    )
    try:
        return listing.read_text()
    except UnicodeDecodeError:
        raise ValueStop(
            f"{what} that {key} names is not a text file: {path}. Set {key} to the path of a "
            f"text file."
        ) from None


def read_phase_classes(path: str | os.PathLike[str]) -> List[List[str]]:
    """Return the classes of each phase from a ``continual.phase_classes`` file.

    The file has one line per phase, phase 0 first, and each line lists the ontology ids of
    that phase separated by whitespace. An empty line raises a ``ValueStop`` that names the
    line, and a class listed twice raises one that names its two phases.
    """
    phases: List[List[str]] = []
    phase_of: dict[str, int] = {}
    listing = read_listed_file(path, "the file of the phases", "continual.phase_classes")
    for number, line in enumerate(listing.splitlines()):
        classes = line.split()
        if not classes:
            raise ValueStop(
                f"{path}, line {number + 1}: no class. Every line lists the "
                f"ontology ids of one phase (continual.phase_classes)."
            )
        for label in classes:
            if label in phase_of:
                raise ValueStop(
                    f"{path}: {label} is listed in phase {phase_of[label]} and "
                    f"again in phase {number}; a class belongs to one phase."
                )
            phase_of[label] = number
        phases.append(classes)
    return phases


def _phase_classes(config: Config) -> Optional[Path]:
    """Return the file of ``continual.phase_classes``, after checking that it lists
    ``continual.num_phases`` phases."""
    path = _config_file(config["continual.phase_classes"])
    if path is not None:
        listed, expected = len(read_phase_classes(path)), config["continual.num_phases"]
        if listed != expected:
            raise ValueStop(
                f"{path} lists {listed} phases, one per line, and "
                f"continual.num_phases is {expected}; the two must agree."
            )
    return path


@dataclass(frozen=True)
class DataRoots:
    """The four locations one split of the corpus is read from, its clip list, and the file
    of each phase's classes.

    ``clip_list`` is a file of clip ids, one per line, and the split keeps those clips
    only. None keeps every clip found. The eval split never has one. ``phase_classes`` is
    the file of :func:`read_phase_classes`, the same for both splits. None splits the
    ontology into phases of equal size (:func:`alphawise.data.audioset.phase_label_ids`).
    """

    images: Path
    wavs: Path
    meta_csv: Path
    ontology: Path
    clip_list: Optional[Path] = None
    phase_classes: Optional[Path] = None

    @classmethod
    def from_config(cls, config: Config, split: str) -> "DataRoots":
        """Take the roots of one split, the train split's clip list, and the file of each
        phase's classes, from a resolved config document."""
        _check_split(split)
        return cls(
            images=Path(config[f"data.{split}.img_root"]),
            wavs=Path(config[f"data.{split}.wav_root"]),
            meta_csv=Path(config[f"data.{split}.meta_csv"]),
            ontology=Path(config["data.ontology"]),
            clip_list=_config_file(config["data.train_clips"]) if split == "train" else None,
            phase_classes=_phase_classes(config),
        )


def no_triplet_message(
    roots: DataRoots, phase: int, kind: str, memory_size: Optional[int] = None
) -> str:
    """Return the message for a phase whose ``kind`` set ("training", "fitting", "evaluation")
    holds no triplet. ``memory_size`` is the exemplar budget of a fitting set, which draws
    nothing at phase 0 and nothing from a budget of 0."""
    if kind == "fitting" and phase == 0:
        return (
            "phase 0 has no fitting set, because phase 0 is the bootstrap and the fit starts "
            "at phase 1. Ask for phases from 1 on, for example --phases 1."
        )
    if kind == "fitting" and memory_size == 0:
        return (
            f"phase {phase}: fusion.data.memory_size is 0, so the fitting set draws no clip. "
            f"Set it above 0, for example --set fusion.data.memory_size=<n>."
        )
    found = f"phase {phase}: no {kind} triplet found under {roots.images} and {roots.wavs}."
    layout = "See data/README.md for the layout it reads."
    if kind == "evaluation":
        return (
            f"{found} The evaluation set draws from every clip found, and a phase without a "
            f"clip of its classes cannot be scored. Point data.eval.* at a split that holds "
            f"clips of every phase (data/README.md describes the layout it reads), or set "
            f"continual.num_phases, continual.classes_per_phase or continual.phase_classes "
            f"so that every phase has some."
        )
    if roots.clip_list is None:
        return (
            f"{found} The {kind} set draws from every clip found (data.train_clips: null). {layout}"
        )
    return (
        f"{found} The {kind} set draws from the clips listed in {roots.clip_list}, and none "
        f"of them has an image, a wav and a label of this phase. To draw from every clip "
        f"found instead, pass --set data.train_clips=null."
    )
