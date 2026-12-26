# Checkpoint layout

Nothing in this directory is committed, and no weights are distributed with this repository.
Every checkpoint is produced by running the pipeline. This file records the layout the code
writes and expects, so a tree produced on one machine can be mounted on another.

## Where checkpoints live

Checkpoints are stored under three roots. Each root can be overridden with an environment
variable, and the defaults are in [`configs/base.yaml`](../configs/base.yaml). Run every
command from the repository root, since the defaults are relative to it:

```bash
export ALPHAWISE_CHECKPOINTS=...           # what training writes and where the registry expects fused runs (default ./checkpoints)
export ALPHAWISE_EXTERNAL_CHECKPOINTS=...  # where the registry reads trained trajectories (default: the checkpoint root)
export ALPHAWISE_BOOTSTRAP=...             # the shared phase-0 bootstraps (default <checkpoints>/bootstrap)
```

The trainer's `--checkpoint-root` names the first root for one run, and the bootstrap root
follows it unless `ALPHAWISE_BOOTSTRAP` is set.

## What training writes

Training writes the shared phase-0 bootstrap once per class order, from the pretrained
backbone:

```
python -m alphawise.train --method bootstrap --class-order forward
<bootstrap root>/<class_order>/phase_0/model_weights_epoch_<e>.pth
```

It trains under the recipe of N (the train block of
[`configs/base.yaml`](../configs/base.yaml), 30 epochs at the global batch 192, every weight
trainable) on the phase-0 classes with no exemplars: 188,645 training triplets in the forward
class order and 27,310 in the reverse one, as the trainer's line for phase 0 reports.

Every trajectory of that class order starts phase 1 from it, and training refuses to start
phase 1 without it, because every method must start from the same phase-0 model for the
comparison to be fair. For the same reason, `--method bootstrap` refuses to run when a
bootstrap already exists, at the target above or wherever the configuration resolves the
class order's bootstrap, and names the file. `--overwrite-bootstrap` replaces it. It stops
while `phase_0/` holds another bootstrap file, a plain `model_weights.pth` or a
`model_weights_epoch_<N>.pth` other than the one it writes, and names the file to move.
Without a bootstrap, `--from-backbone` starts phase 1 from the pretrained backbone, which is
not the protocol of the paper. A trajectory then writes

```
python -m alphawise.train --method ewc --class-order forward
<checkpoint root>/<method>_<class_order>/phase_<p>/model_weights_epoch_<e>.pth
```

for example `checkpoints/ewc_forward/phase_3/model_weights_epoch_30.pth`. Each phase starts
from the checkpoint of the phase before it, the file of the configured epoch count, so
`--phases` takes consecutive phases, and `--phases 4,5,6,7` continues phase 3 of the same
directory. A phase whose checkpoint exists stops the run unless `--overwrite` is passed, so
an interrupted trajectory continues with `--phases`, starting at its first phase that has no
checkpoint, and needs no `--overwrite`. `--start-checkpoint PATH` names the start of the
first phase of `--phases` in place of that checkpoint. The run also stops for a phase outside
1 to `continual.num_phases - 1`, since phase 0 belongs to `--method bootstrap`, and when a
phase folder holds a file of a higher epoch count than the run writes. In that case, move the
file or train under another `--checkpoint-root`.

## What fusion writes

`python -m alphawise.fusion.fit --out-dir <run directory>` writes, per phase, into
`<run directory>/phase_<p>/`:

- `learnable_wiseft_model.pth`: the materialized fused checkpoint, same architecture and
  size as either endpoint.
- `learned_alphas.pth`: the 499 pre-sigmoid logits (`beta`) and the coefficients (`alphas`),
  stored with the names of the two endpoints, the class order, and the objective.

The registry expects a fused run at `<checkpoint root>/<key>_<class_order>`, for example
`--out-dir checkpoints/alphawise_n_ewc_forward` for the key `alphawise_n_ewc`.

The fit never replaces these files without `--overwrite`. It checks every phase before the
first one, so an interrupted fit continues with `--phases` and the phases that are missing.

## How evaluation finds runs

[`configs/checkpoints/registry_840.yaml`](../configs/checkpoints/registry_840.yaml) maps
each method key to its run directory and phase list, `<key>_<class_order>` under the root
its producing command writes to. An entry is a mapping with `root`, a run directory, or
`path`, a template in which `{phase}` stands for the phase number, and with `phases`, a list
such as `[1, 2, 3]`. A `path` takes precedence over `root` and `filename`. `filename: null`
means "take the highest-numbered `model_weights_epoch_<N>.pth` present", and at phase 0 a
plain `model_weights.pth` is taken first, as the trainer reads its bootstrap. When a phase
folder holds several epoch files, the evaluation and the fit read the file that `filename`
names, or the highest one when `filename` is null. When your directory names differ, override
the entries in a config overlay rather than in code.

The evaluation prints one line for every checkpoint it loads. It stops for a checkpoint that
lacks a tensor of the backbone and for a phase of the evaluation split without a sample.

The artifact driver, `experiments/paper/reproduce.py`, checks the run directories that its
input lists name and does not follow `path`. For an entry by `path`, print the commands of
the artifact with `--dry-run` and run them by hand.
