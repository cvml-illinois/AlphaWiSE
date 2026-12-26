"""The rules that read a corpus off disk and need neither torch nor the audio stack: the clip
id in a file name, the wav of each clip, the segment csv, and the ontology.

The dataset (:mod:`alphawise.data.audioset`) and the draw of the evaluation subset
(:mod:`alphawise.eval.subset`) both read through this module, so a clip is named, labeled,
and paired with its wav in one way.
"""

import csv
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from ..utils.checks import ValueStop, check_file

YT_ID_LENGTH = 11

# A wav is named Y<id>.wav, <id>.wav, or <id>_<start>_<end>.wav, where <id> is the
# 11-character YouTube id, which may itself start with "Y" and contain "_" and "-". The three
# stems are 12, 11, and at least 15 characters long, so the length of the name decides the
# form. Character classes are spelled out because \d would also match digits of other scripts.
_CLIP_ID = rf"[A-Za-z0-9_-]{{{YT_ID_LENGTH}}}"
_NUMBER = r"[0-9]+(?:\.[0-9]+)?"
_WAV_STEM = re.compile(rf"Y(?P<prefixed>{_CLIP_ID})|(?P<id>{_CLIP_ID})(?:_{_NUMBER}_{_NUMBER})?")
#: How a command gets the segment csv that it reads, the end of every message about that file.
SEGMENT_CSV_WAY_ON = (
    "Point data.train.meta_csv or data.eval.meta_csv, whichever split is read (or --meta-csv, "
    "where a command has it), at the file, or set AUDIOSET_TRAIN_CSV or AUDIOSET_EVAL_CSV."
)
#: Wav roots whose skipped names were reported. Every phase reads the corpus again, so this
#: keeps the report to one line per root and process.
_REPORTED_WAV_ROOTS: Set[str | os.PathLike[str]] = set()


def extract_yt_id(path: str) -> Optional[str]:
    """Return the clip id of an image, the first 11 characters of its name, or None if too short.

    A leading "_" is part of the id, so it must not be stripped.
    """
    basename = Path(path).name
    if len(basename) < YT_ID_LENGTH:
        return None
    return basename[:YT_ID_LENGTH]


def wav_clip_id(path: str) -> Optional[str]:
    """Return the clip id of a wav named Y<id>.wav, <id>.wav, or <id>_<start>_<end>.wav, else None.

    A 12-character stem that starts with "Y" is the Y<id> form, an 11-character stem is the
    id itself (also when it starts with "Y"), and a longer stem is the id followed by
    _<start>_<end>, two numbers.
    """
    match = _WAV_STEM.fullmatch(Path(path).stem)
    return None if match is None else match["prefixed"] or match["id"]


def build_wav_lookup(wav_paths: Sequence[str]) -> Tuple[Dict[str, str], List[str]]:
    """Return the lookup from clip id to wav path and the list of skipped paths.

    The id is read by :func:`wav_clip_id`, and a name in none of the three forms is skipped.
    When one id has several wavs, the last path in the given order is kept.
    """
    lookup: Dict[str, str] = {}
    skipped: List[str] = []
    for path in wav_paths:
        clip = wav_clip_id(path)
        if clip is None:
            skipped.append(path)
        else:
            lookup[clip] = path
    return lookup, skipped


def report_skipped_wavs(root: str | os.PathLike[str], skipped: Sequence[str]) -> None:
    """Print one line, once per root, when wavs under ``root`` were skipped for their name."""
    if not skipped or root in _REPORTED_WAV_ROOTS:
        return
    _REPORTED_WAV_ROOTS.add(root)
    print(
        f"skipped {len(skipped)} wav files under {root} whose names have none of the forms "
        f"Y<id>.wav, <id>.wav and <id>_<start>_<end>.wav, for example {Path(skipped[0]).name}",
        flush=True,
    )


def read_ontology(path: str | os.PathLike[str]) -> Dict[str, str]:
    """Return a dict from label id to class name, in the order of the ontology file, or raise a
    ``ValueStop`` that names the file if it is not a JSON list of one or more classes, each with
    an id and a name."""
    way_on = (
        "Point data.ontology (or --ontology, where a command has it) at the file, or set "
        "AUDIOSET_ONT."
    )
    ontology = check_file(path, "the ontology", way_on)
    try:
        with open(ontology) as handle:
            names = {entry["id"]: entry["name"] for entry in json.load(handle)}
        if names:
            return names
    except (ValueError, TypeError, KeyError):  # not JSON, or JSON of another shape
        pass
    raise ValueStop(
        f"the ontology has to be a JSON list of classes, each with an id and a name, and no such "
        f"list was read from {path}. {way_on}"
    )


def read_label_csv(path: str | os.PathLike[str]) -> Dict[str, List[str]]:
    """Return a dict from clip id to label ids, read from a segment csv.

    The rows of the csv are ``id, start, end, labels``. AudioSet writes a space after every
    comma and quotes the labels as one field, ``"/m/a,/m/b"``. A quote that follows a space
    does not open a field, so the labels of such a row arrive as several fields, while a csv
    without the spaces, as a spreadsheet or a data-frame library writes it, delivers them as
    one. Every label field is therefore split on commas, which reads both kinds of file the
    same way. A row that starts with ``#`` is a comment, wherever it stands, and an empty row
    is skipped.
    """
    segments = check_file(path, "the segment CSV", SEGMENT_CSV_WAY_ON)
    id_to_labels = {}
    with open(segments) as handle:
        for row in csv.reader(handle):
            if not row or row[0].startswith("#"):
                continue
            id_to_labels[row[0]] = [
                label.strip() for field in row[3:] for label in field.replace('"', "").split(",")
            ]
    return id_to_labels


def read_segments(path: str | os.PathLike[str], clips: Set[str]) -> Dict[str, List[str]]:
    """Return what :func:`read_label_csv` reads, or raise a ``ValueStop`` that names the file if
    it labels none of ``clips``, the ids of the clips on disk, since no triplet could then be
    drawn. An empty file, a file that is no segment csv, and the csv of another split label none
    of them. Without a clip on disk the csv is not at fault, and the ``ValueStop`` is not raised."""
    try:
        id_to_labels = read_label_csv(path)
    except UnicodeDecodeError:  # not a text file
        id_to_labels = {}
    if clips and not any(any(id_to_labels.get(clip, ())) for clip in clips):
        raise ValueStop(
            f"the segment CSV labels none of the {len(clips)} clips that were found: {path}. "
            f"Each row of a segment CSV holds a clip id, a start, an end, and the labels of the "
            f"clip. {SEGMENT_CSV_WAY_ON}"
        )
    return id_to_labels
