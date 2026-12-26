# Data layout

Nothing in this directory is committed. It holds either the synthetic smoke corpus, which
is generated on demand, or your copy of AudioSet, which you assemble once. Every location
below can also lie elsewhere, named by an environment variable, so nothing needs to be inside
the repository tree.

## Synthetic corpus (no download, no GPU)

The smoke pipeline generates a tiny corpus with the same on-disk layout as AudioSet and runs
the whole pipeline on it:

```bash
python -m alphawise.data.synthetic --out data/synthetic
# or: make smoke
```

Generation is deterministic under its seed (42 by default), and the train and eval splits
draw disjoint clip sets.

## Real AudioSet

AudioSet is distributed as YouTube segment ids. You download the media yourself. The pipeline
reads one directory of extracted frames (jpg) and one of audio clips (wav) per split, plus
the segment CSVs and the ontology:

```
<data root>/
├── train/
│   ├── img/                            frames, named <video id>*.jpg
│   ├── wav/                            clips, named Y<video id>.wav, <video id>.wav, or <video id>_<start>_<end>.wav
│   └── unbalanced_train_segments.csv   the official AudioSet segment list
├── eval/
│   ├── eval_img/
│   ├── eval_wav/
│   └── eval_segments.csv
└── ontology/ontology.json              the official AudioSet ontology
```

The paper uses one frame and one audio clip per segment. An evaluation frame is taken at the
middle of its segment. A training frame is taken at one of ten evenly spaced times from the
start to the end of its segment, drawn uniformly at random. Each audio clip covers its whole
segment.

A segment CSV may be written with or without a space after its commas, and with or without
rows that start with `#`.

The default root is `./data`. Override the root or any single location:

```bash
export ALPHAWISE_DATA_ROOT=/path/to/audioset
# or per location:
export AUDIOSET_TRAIN_IMG=... AUDIOSET_TRAIN_WAV=... AUDIOSET_TRAIN_CSV=...
export AUDIOSET_EVAL_IMG=...  AUDIOSET_EVAL_WAV=...  AUDIOSET_EVAL_CSV=...
export AUDIOSET_ONT=...
```

### Clip ids and clip lists

Every file is matched to its clip by the clip's 11-character YouTube id, which may contain
`_` and `-`. An image's id is the first 11 characters of its name. A wav's id is read from
one of three name forms, `Y<id>.wav`, `<id>.wav`, and `<id>_<start>_<end>.wav`. The length of
the name decides the form. A 12-character stem that starts with `Y` is the `Y<id>` form, an
11-character stem is the id itself (also when the id starts with `Y`), and a longer stem is
the id followed by `_<start>_<end>`. When one id has several wavs, the last name in sorted
order is read. A wav whose name is in none of the three forms belongs to no clip and is left
out, and the loaders print one line with the number of such files and an example name.
`wav_clip_id` in [`alphawise/data/clip_files.py`](../alphawise/data/clip_files.py) defines
the rule.

The eval split keeps every clip found. The train split keeps the clips of the list named by
`data.train_clips`, a file of clip ids, one per line, read under `configs/` when the path is
relative. Two lists ship in [`configs/splits/`](../configs/splits/):

| List | Clip ids | Training index of |
|---|:---:|---|
| `train_clips_normal_ewc_lwf.txt` | 340,869 | the phase-0 bootstrap, N, EWC, LwF, and every coefficient fit (the default of `configs/base.yaml`) |
| `train_clips_icarl_der_cclip.txt` | 12,448 | iCaRL, DER, and C-CLIP (`configs/method/icarl.yaml`, `der.yaml`, and `cclip.yaml`) |

Each list holds the clips of phases 0 to 7, the same clips in both class orders, and the
two lists share no clip. With every listed clip on disk, the first list gives the bootstrap
188,645 training triplets in the forward class order and 27,310 in the reverse one, and N,
EWC, and LwF 187,210 / 34,102 / 27,340 / 41,408 / 14,873 / 9,028 / 28,150 in phases 1 to 7 of
the forward order. The second gives iCaRL and C-CLIP 7,962 / 2,007 / 1,845 / 2,453 / 1,324 /
1,105 / 1,735, and DER the same except 13,838 at phase 1. Each count of phases 1 to 7
includes the replayed exemplars, 840 per phase (DER 6,716 at phase 1).

A listed clip whose image or wav is missing is left out. The trainer prints, for every phase,
how many of the listed clips it found, and warns once per run when some are missing. Every
phase then holds fewer triplets than above. A training phase or a fitting set in which no
triplet is found stops with a message that names the clip list. A training phase with fewer
triplets than one batch per process stops as well. `data.train_clips: null` keeps every clip
found under the train roots, which is how the synthetic corpus is read
([`experiments/paper/artifacts/smoke.yaml`](../experiments/paper/artifacts/smoke.yaml)).

### Phase splits

The eight phases of 79 classes each, the bootstrap phase 0 and the incremental phases 1 to 7,
are declared in [`configs/base.yaml`](../configs/base.yaml), not by files in this directory.
The split is derived from the ontology and the class order at load time, so there is no split
file to download. The trainer, the evaluation, and two scripts of `experiments/analysis/`,
`alpha_decomposition.py` and `retrieval_example.py`, take the class order from
`--class-order forward` or `--class-order reverse`. The coefficient fit and the other scripts
of that folder that need the class order read it from `continual.class_order` of their
config, so a fit of reverse-order trajectories needs a config that sets
`continual.class_order: reverse` and names the reverse trajectories as its endpoints, as
`experiments/analysis/configs/fusion/normal_ewc_reverse.yaml` does.

For phases of your own, `continual.phase_classes` names a text file with one line per phase,
phase 0 first. Each line holds the ontology ids of its phase, separated by spaces, and the
file has `continual.num_phases` lines. A relative path is read under `configs/`, and
`--class-order reverse` reads the lines last to first. An id outside the ontology, an id in
two phases, an empty line, and a line count other than `continual.num_phases` each stop the
command with a message. The trainer and the evaluation report the classes of the ontology
that no phase holds.
