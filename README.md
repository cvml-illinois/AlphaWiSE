# AlphaWiSE: Adaptive Weight Interpolation for Continual Multimodal Representation Learning

This repository contains the official code for the paper *AlphaWiSE: Adaptive Weight
Interpolation for Continual Multimodal Representation Learning* (Transactions on Machine
Learning Research, 2026) by Sarthak Jain<sup>1,\*</sup>, Qiran Hu<sup>1,\*</sup>, Zhen
Zhu<sup>1,2,†</sup>, and Yaoyao Liu<sup>1</sup>.

<sup>1</sup> University of Illinois Urbana-Champaign, <sup>2</sup> Google DeepMind

\* Equal contribution. † Work performed during PhD at UIUC.

- arXiv: https://arxiv.org/abs/2607.15094
- OpenReview: https://openreview.net/forum?id=S7Wo2EGOHt
- Project page: https://cvml-illinois.github.io/alphawise-project/

**Summary:** a continual-learning checkpoint commits every retrieval direction to one
stability-plasticity trade-off. Interpolating two frozen checkpoints with one learned
coefficient per parameter tensor yields a model that improves on the better of the two in
most average retrieval measures, at no extra inference cost.

![Animation of the fused model as three stacks of tiles.](docs/alphawise_fused_model.gif)

The fused model is drawn as three stacks of tiles, one for each of its encoders (image,
text, and audio). Each tile is one parameter tensor, colored by its learned coefficient on
a scale from teal (Elastic Weight Consolidation, EWC) to purple (sequential fine-tuning,
N).

## Approach

AlphaWiSE fuses two frozen AudioCLIP checkpoints trained over the same phase sequence, the
two endpoints of the interpolation. One is the plastic endpoint `theta_un` from sequential
fine-tuning (N), and the other is a stability endpoint `theta_reg` from Elastic Weight
Consolidation (EWC), Learning without Forgetting (LwF), or iCaRL. For each of the 499
corresponding parameter tensors, it learns one coefficient,

    theta_p = alpha_p * theta_un_p + (1 - alpha_p) * theta_reg_p,    alpha_p = sigmoid(beta_p)

and optimizes only the 499 betas, on the 840-exemplar memory plus a class-balanced draw
from the current phase (the fitting-set sizes and the reasoning are recorded in
[configs/fusion/_base.yaml](configs/fusion/_base.yaml)). The fit minimizes the retrieval
loss of Eq. 3 of the paper, the average of the six directed InfoNCE losses between audio,
image, and text, plus the kernel-norm penalty of AudioCLIP's audio encoder (Appendix D).
The fused tensors are then written into a single standalone checkpoint with the same
architecture, the same parameter count, and the same inference cost as either endpoint.

```python
import torch
from alphawise.fusion.core import TensorWiseInterpolation

model = TensorWiseInterpolation(
    endpoint_un="checkpoints/normal_forward/phase_7/model_weights_epoch_30.pth",
    endpoint_reg="checkpoints/ewc_forward/phase_7/model_weights_epoch_30.pth",
    init_alpha=0.5,
)
# 499 coefficients: 152 image, 149 text, 195 audio, 3 temperature. Both endpoints are frozen,
# so backward() reaches model.beta and nothing else.
optimizer = torch.optim.Adam(model.beta.parameters(), lr=1e-3)
# One pass over the fitting set, on model.device. The fit of the paper takes 150 epochs.
for audio, image, text, batch_indices in batches:
    _, loss = model(audio, image, text, batch_indices)
    optimizer.zero_grad()
    loss.mean().backward()
    optimizer.step()

torch.save(model.materialize(), "fused.pth")
```

Holding every coefficient at 0.5 instead of fitting it gives the WiSE-FT baseline, the
fixed blend of the paper. WiSE-FT (Wortsman et al., *Robust Fine-Tuning of Zero-Shot
Models*, CVPR 2022) interpolates the weights of two models with one coefficient, so
`alphawise/fusion/wiseft.py` is a thin wrapper over the
same code and not a second implementation. The command that writes a fixed blend is the fit
itself with `configs/fusion/wiseft_half.yaml`, as
[experiments/README.md](experiments/README.md) shows. See
[alphawise/fusion/core.py](alphawise/fusion/core.py) and
[alphawise/fusion/fit.py](alphawise/fusion/fit.py).

## Applying the pipeline to your own model

The interpolation itself has no AudioCLIP knowledge. `blend` works on any two
state-dict-compatible checkpoints of any architecture. It takes one coefficient for each
tensor you name and passes the unnamed entries of the second checkpoint (buffers) through
untouched:

```python
import torch
from alphawise.fusion import blend

plastic_sd = torch.load("finetuned.pt", map_location="cpu")  # two state dicts of one architecture
stable_sd = torch.load("regularized.pt", map_location="cpu")
alphas = {name: 0.6 for name, _ in MyNet().named_parameters()}  # the tensors to interpolate
fused_sd = blend(plastic_sd, stable_sd, alphas)  # alpha * plastic + (1 - alpha) * stable
```

To fit the coefficients instead of choosing them, wrap your model in `TensorWiseBlend`. It
holds one coefficient per parameter tensor of the model, all starting at 0.5, and these
coefficients are its only trainable tensors:

```python
import torch
from alphawise.fusion import TensorWiseBlend

finetuned = torch.load("finetuned.pt", map_location="cpu")
regularized = torch.load("regularized.pt", map_location="cpu")
fused = TensorWiseBlend(MyNet(), finetuned, regularized)  # shared architecture
optimizer = torch.optim.Adam(fused.beta.parameters(), lr=1e-3)
for images, labels in memory_loader:  # your exemplar memory and your loss
    loss = torch.nn.functional.cross_entropy(fused(images), labels)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# alpha * finetuned + (1 - alpha) * regularized, per tensor
torch.save(fused.materialize(), "fused.pt")
```

Both checkpoints stay frozen and must share every parameter name and shape. Everything
specific to this paper (the memory construction, the retrieval objective, the phase
sequence) sits outside this class. One architectural caveat carries over to other models.
Buffers come from the second checkpoint unblended, so interpolate models whose
normalization layers keep no running statistics (GroupNorm, LayerNorm), not models with
BatchNorm.

## Installation

The code requires `python>=3.11`, `torch>=2.6,<2.16`, and a `torchvision` built against the
same torch release (`>=0.21` is the pairing for torch 2.6). The upper bound excludes torch
2.16, which has no `torch.jit.load`, the function that reads OpenAI's CLIP checkpoints from
their TorchScript archives. NumPy is capped below 2.5, and a
newer NumPy shadowing the one torchvision was compiled against fails at import with
`operator torchvision::nms does not exist`. Each minimum version is required for correct
behavior, and [pyproject.toml](pyproject.toml) records the reason next to it. The code is
tested on Python 3.11 and 3.12.

Run the commands below in a virtual environment with Python 3.11 or later, so that `python`
and `pip` are those of the environment.

```bash
git clone https://github.com/cvml-illinois/AlphaWiSE.git
cd AlphaWiSE && pip install -e .
python scripts/fetch_assets.py
```

`fetch_assets.py` downloads the three files of the AudioCLIP backbone from their public
sources, saves one of them, OpenAI's ViT-B/32 checkpoint, as the state dict `ViT_CLIP.pt`,
and verifies every file against the SHA-256 digest embedded in the script.
`python scripts/fetch_assets.py ViT-B-16.pt ViT-L-14.pt` adds the CLIP backbones of
Table 5. To use a copy you already have, set `ALPHAWISE_ASSETS` to that directory.
`ALPHAWISE_ASSET_BASE_URL` names a mirror. [assets/README.md](assets/README.md) lists
each file, its source, and its digest. The figure renderers need the `analysis` extra,
`pip install -e ".[analysis]"`.

The development checks need the `dev` and `analysis` extras.
`uv sync --locked --extra dev --extra analysis` builds an environment in `.venv` with the
package, both extras, and every version taken from the shipped `uv.lock`. Without uv,
`pip install -e ".[dev,analysis]"` adds both extras to the environment you have.
`pip install -e .` resolves the dependencies from the minimum versions above and does not
read `uv.lock`, while `uv sync` and `uv run` install the versions it pins.

## Quick start

The whole pipeline runs on a generated corpus with the same on-disk layout as AudioSet, so
no dataset has to be downloaded first:

```bash
make smoke
```

This runs the tests, writes a synthetic mini-corpus, trains a short phase sequence, fits
the coefficients, materializes the fused checkpoint, evaluates it, and renders a table in
the shape of Table 1. It takes about 10 minutes on eight CPU cores and needs about 10 GB
of memory and 7 GB of free disk space, but no GPU, no AudioSet, and no environment
variables. Its only prerequisite is the installation step,
which provides the dependencies and the backbone assets. Its numbers are meaningless as
results, since each model trains for one epoch on a few generated clips. The run
demonstrates that the stages connect. `make test` runs the tests alone.

`make check` runs the development checks, the targets `lint`, `contracts`, `deadcode`,
`proof`, `types`, `test-properties`, and `test`. It needs the `dev` and `analysis` extras
that the Installation section names. With the environment that `uv sync` builds, run it as
`make check PYTHON=.venv/bin/python`. The result of `types` depends on the type
information that the installed libraries ship, so it is reproducible with the versions of
`uv.lock`.

## Data

AudioSet is distributed as metadata referencing YouTube videos. The media are not
redistributable and clips are removed over time, so the corpus itself is never shipped. You
assemble a copy once and point the pipeline at it. [data/README.md](data/README.md)
documents the on-disk layout the loaders parse, the segment CSVs and ontology they
expect, and the environment variables that name an existing copy.

The benchmark is deterministic given a copy. The training clips are those of the two clip
lists in `configs/splits/` (see [data/README.md](data/README.md)), and the class-to-phase
partition, the per-phase candidate pools, and the exemplar selections are derived in code
from the ontology and the segment CSVs. On a copy with fewer clips, the scores differ from
the published numbers for reasons unrelated to the method. The evaluation therefore refuses
to run on fewer than 7,000 evaluation samples.
For a corpus of your own, `--set eval.min_eval_samples=0` on the evaluation turns this
check off, `data.train_clips: null` keeps every clip found, and `continual.phase_classes`
names a file that lists the classes of each phase.

## Checkpoints

No weights are distributed with this repository. Every checkpoint is produced by running
the pipeline. [checkpoints/README.md](checkpoints/README.md) documents the layout
training writes and evaluation expects, and
[configs/checkpoints/registry_840.yaml](configs/checkpoints/registry_840.yaml) maps every
method key to the directory its run is expected in. Training writes under
`ALPHAWISE_CHECKPOINTS` (default `./checkpoints`), and the registry reads the trajectories,
the training runs over phases 1 to 7, from the same root unless
`ALPHAWISE_EXTERNAL_CHECKPOINTS` names a copy trained elsewhere. The fit writes into its
`--out-dir`, and the registry expects the fused checkpoints under `ALPHAWISE_CHECKPOINTS`.
Instead of a directory, a registry entry may declare `path`, a template in which
`{phase}` stands for the phase number. Each artifact config in
`experiments/paper/artifacts/` declares the inputs its commands need, and the driver
`experiments/paper/reproduce.py` reports what is missing before it runs the step that needs
it.

## Benchmark protocol

| Phase | Classes | Role |
|---|:---:|---|
| 0 | 79 | Shared bootstrap, trained once per class order with `--method bootstrap` |
| 1 to 7 | 79 each | Trained in sequence. Earlier data are reachable only through the exemplar memory |

Evaluation is directed retrieval on audio-to-text, image-to-audio, and image-to-text,
reported as recall at 1 (R@1) and mean average precision (mAP) over a per-phase 79-class
candidate pool. After each phase, the model is evaluated on the pools of all phases seen so
far, and its score is the mean over these pools. Table 1 reports the mean of that score
over phases 1 to 7 (Average) and the score after phase 7 (Last Phase). The audio encoder
uses GroupNorm rather than BatchNorm, so interpolated affine parameters are never paired
with mismatched running statistics.

## Usage

Train the shared phase-0 bootstrap once, then one continual-learning trajectory per
endpoint. `--method` loads `configs/method/<name>.yaml` as the last config overlay, so one
option selects both the implementation and the hyperparameters of the paper:

```bash
python -m alphawise.train --method bootstrap --class-order forward
python -m alphawise.train --method normal --class-order forward
python -m alphawise.train --method ewc --class-order forward
```

Each trajectory trains phases 1 to 7 and starts phase 1 from the bootstrap. Every command
runs from the repository root, since the default paths are relative to it. On four GPUs,
replace `python -m alphawise.train` with
`torchrun --standalone --nproc_per_node=4 -m alphawise.train`. `train.batch_size` (192) is
the global batch, so each of the four processes takes 48. When loading limits the speed
of training, raise `train.dataloader.num_workers` (8 per process by default) with `--set`.
The coefficient fit reads the same key, and the draws of a seeded fit depend on the number
of workers, so keep the default for the fit.

Fit the interpolation coefficients between two finished trajectories:

```bash
python -m alphawise.fusion.fit \
  --config configs/fusion/normal_ewc.yaml \
  --out-dir checkpoints/alphawise_n_ewc_forward
```

The fit writes one fused checkpoint and one coefficient file per phase.
[experiments/README.md](experiments/README.md) lists the commands of the pairings N+LwF and
N+iCaRL, the five fitting seeds, and the fixed blends.

Evaluate registered checkpoints over the phase sequence:

```bash
python -m alphawise.eval.runner \
  --config configs/checkpoints/registry_840.yaml \
  --method bootstrap --method normal --method ewc --method alphawise_n_ewc \
  --class-order forward \
  --out results/runs/n_ewc_forward.csv
```

The evaluation writes one CSV per call, with the rows of every `--method` it names.

A command that trains, fits, merges, evaluates, or scans a model never replaces its result
without `--overwrite`. A command that renders tables or figures from results always
replaces its output. `ALPHAWISE_OVERWRITE=1` turns the option on in every command that has
it, and phase 0 has an option of its own, `--overwrite-bootstrap`. An interrupted run
needs neither. Continue it with `--phases` and the phases that are missing, for example
`--phases 4,5,6,7`.

The trainer, the fit, and the evaluation take `--config` for an overlay of
`configs/base.yaml` and `--set KEY=VALUE` for a single key. A file named by `--config` is
read as given and, when it is not found there, under `configs/`. A file named in an
`includes:` line is read relative to the file that includes it and, when it is not found
there, under `configs/`. Except in the checkpoint registry, `--set` changes only keys that
exist, so a mistyped key stops the command. When a key set by a `--config` file ends up
with another value because a file included by a later `--config` file, or the trainer's
`--method` file, sets it again, the command reports the key in one line. When one of the
three commands cannot proceed because an input file is missing or a key is unknown, it
prints one message that says what is wrong and what to do next, and ends with exit code 1.
When the trainer runs under `torchrun`, `torchrun` adds a traceback of its own below that
message. Any other Python traceback in such a case is a defect. Please report it with the
command that produced it.

## Fusing two checkpoints of your own

The fit fuses two checkpoints of the shipped backbone per phase with one config overlay,
whatever code trained them and wherever they are stored. A path template names each
endpoint, and `{phase}` stands for the phase number. The train split keeps every clip found
when `train_clips` is null, while the shipped default keeps the clips of the paper's runs.
Phases are consecutive blocks of `classes_per_phase` ontology classes, phase 0 included,
and `num_phases` counts them.

```yaml
# my_run.yaml
includes: [fusion/_base.yaml]
fusion:
  source:
    un:  {method: my_ft,  path: "/runs/ft/task{phase}/final.pt"}     # weighted by alpha
    reg: {method: my_ewc, path: "/runs/ewc/task{phase}/final.pt"}    # weighted by 1 - alpha
  phases: [1, 2, 3]
continual: {classes_per_phase: 50, num_phases: 4}
data:
  train_clips: null
  ontology: /data/my_corpus/ontology.json
  train: {img_root: /data/my_corpus/train/img, wav_root: /data/my_corpus/train/wav, meta_csv: /data/my_corpus/train/segments.csv}
  eval:  {img_root: /data/my_corpus/eval/img,  wav_root: /data/my_corpus/eval/wav,  meta_csv: /data/my_corpus/eval/segments.csv}
eval: {min_eval_samples: 0}
checkpoints:
  registry:
    forward:
      my_fused: {root: runs/my_fused, filename: learnable_wiseft_model.pth, phases: [1, 2, 3]}
```

```bash
python -m alphawise.fusion.fit --config my_run.yaml --out-dir runs/my_fused
python -m alphawise.eval.runner --config my_run.yaml --method my_fused --class-order forward --out results/my_fused.csv
```

The fit writes `runs/my_fused/phase_<p>/learnable_wiseft_model.pth` and
`learned_alphas.pth`. Both endpoint files must exist and hold the whole state dict of the
backbone, and the fit stops when the two endpoints are equal. When the classes of your
phases are not consecutive blocks of the ontology, `continual.phase_classes` names a file
with one line of class ids per phase ([data/README.md](data/README.md)). Train under
another `--checkpoint-root` when the memory size or the epochs differ from a run you keep.
[checkpoints/README.md](checkpoints/README.md) describes the registry entries, and
[experiments/analysis/README.md](experiments/analysis/README.md) names the scripts that
read an endpoint by `path`.

## Evaluating and comparing against the paper

Each artifact below runs the full evaluation protocol behind one result of the paper. Train
or mount the checkpoints it names and run it, and you get the same tables and figures
computed over your runs. That is the intended workflow for comparison. Add your own method
to the registry, and the evaluation scores it under exactly the protocol of the
published baselines, not under a reimplementation of it. The transfer measures
(`python -m alphawise.eval.transfer matrix`) and the retention figure
(`python -m alphawise.analysis.curves`) take such a method through `--method KEY`, which
adds it to the paper's rows and series.

```bash
python experiments/paper/reproduce.py --list-artifacts
python experiments/paper/reproduce.py --artifact main_comparison --verify
```

| Artifact | Protocol it runs | Command |
|---|---|---|
| `main_comparison` | Table 1, the main comparison: 19 methods, three retrieval directions, phase-averaged and last-phase. The AlphaWiSE rows are means over five fitting seeds | `python experiments/paper/reproduce.py --artifact main_comparison` |
| `objective_ablation` | Table 2, the coefficient-objective study: one pairing refitted under four objectives, five seeds each | `python experiments/paper/reproduce.py --artifact objective_ablation` |
| `transfer_metrics` | Table 3, backward and forward transfer over the full phase-by-phase matrix | `python experiments/paper/reproduce.py --artifact transfer_metrics` |
| `retention_curves` | Figure 3, retention curves per phase and direction, seed means with bands of one standard deviation | `python experiments/paper/reproduce.py --artifact retention_curves` |
| `embedding_tsne` | Figure 4, the embedding structure, each continual-learning checkpoint against its AlphaWiSE fusion | `python experiments/paper/reproduce.py --artifact embedding_tsne` |
| `coefficient_profile` | Figure 5, the learned coefficient profile by depth and parameter type | `python experiments/paper/reproduce.py --artifact coefficient_profile` |

These six artifacts are Tables 1 to 3 and Figures 3 to 5.
[experiments/README.md](experiments/README.md) and
[experiments/analysis/README.md](experiments/analysis/README.md) map every other table,
figure, and appendix of the paper to the commands that produce it.

The repository ships the pipeline, not numbers or weights, so `--verify` is structural.
After the steps, it checks that every step produced the files it declares. Before each
step, the driver reports every declared input of that step that is absent on your machine
and stops. Compare the regenerated tables with the published paper. Each artifact config
carries provenance notes stating how its numbers were produced. Every resolved command is
printed, so the driver can be bypassed and any step rerun by hand. A second run of an
artifact that evaluates or fits needs `--overwrite`, which lets its steps replace the
results of the first.

Every AlphaWiSE row of Tables 1 to 3 is the mean over five coefficient fits that differ
only in `fusion.data.seed` (42 and 0 to 3). The artifact configs list the five runs under
`artifact.seed_runs`, and the renderers print the mean with the sample standard deviation
beneath it.

Figures 1 and 2 are drawings, so they are not artifacts here. The retrieval outcomes of
the query in Figure 1 come from `experiments/analysis/retrieval_example.py` (Appendix M).

## Repository structure

```
alphawise/
  models/           AudioCLIP backbone; factory.py is the only supported constructor
  data/             phase datasets, the exemplar memory, the fusion fitting set, the synthetic corpus
  train/            one training loop and one module per continual-learning method
  fusion/           blend.py and core.py blend, fit.py fits the coefficients or fixes them at a constant
  eval/             directed retrieval metrics, the phase transfer matrix, backward and forward transfer
  analysis/         renderers for the machine-generated tables and figures of the paper
  continual_cls/    the class-incremental image benchmarks of Table 5 (CIFAR-100, ImageNet-R)
  continual_audio/  the class-incremental audio benchmark of Table 5 (UrbanSound8K)
  continual_clip/   the CLIP components that the two benchmarks share
  utils/            paths, seeding, checkpoint reading, the shared checks for user errors
assets/             backbone initializations (not committed; see its README for files and digests)
checkpoints/        training and fusion outputs (not committed; its README documents the layout)
configs/            the base config, one config per method and per fusion variant, the checkpoint registry, the clip lists
data/               the synthetic corpus or your AudioSet copy (not committed; layout in its README)
docs/               the animation at the top of this README
experiments/
  paper/            Tables 1 to 3 and Figures 3 to 5 as artifacts, run by reproduce.py
  analysis/         the experiments of Sections 4.6 to 4.9 and Appendices F to K, table by table, and the retrieval example of Appendix M
licenses/           the terms of the vendored code and of the pretrained initializations
results/            artifact outputs (not committed; its README says what lands where)
scripts/            fetch_assets.py and the two drivers of the Table 5 benchmarks
tests/              library/ and paper/ (make test), properties/ (make test-properties), and smoke.sh, the end-to-end pipeline check on synthetic data
```

## Notes on reproducibility

Training sets no random seed unless `--seed` is passed. With `--seed`, a run is repeatable
but not deterministic. The autotuning of cuDNN and the nondeterministic CUDA kernels stay
enabled, so a seeded run repeats its sample order and initialization, not necessarily its
floating-point results. Under `--seed`, the random draws inside the trainer's loader
workers, those of the audio augmentation, repeat from epoch to epoch.

A fixed blend involves no random draw, so its two endpoints determine it. A coefficient
fit is seeded through `fusion.data.seed`, which sets the class-balanced draw, the
minibatch order, and the audio augmentation. Across the five fitting seeds of the paper,
the standard deviation of every AlphaWiSE cell of Tables 1 to 3 is at most 0.0014
(Appendix I.1). The evaluation takes its own `--seed`, 42 by default.

## Citation

```bibtex
@article{jain2026alphawise,
  title   = {{AlphaWiSE}: Adaptive Weight Interpolation for Continual Multimodal Representation Learning},
  author  = {Jain, Sarthak and Hu, Qiran and Zhu, Zhen and Liu, Yaoyao},
  journal = {Transactions on Machine Learning Research},
  issn    = {2835-8856},
  year    = {2026},
  url     = {https://openreview.net/forum?id=S7Wo2EGOHt}
}
```

## Acknowledgments

This research is supported by the National Artificial Intelligence Research Resource Pilot
Awards NAIRR250199, NAIRR260019, and NAIRR260077, the AMD University Program's AI & HPC
Cluster, NVIDIA Academic Grant Program, and Lambda's Research Grant. Computational
resources are also provided by Delta and DeltaAI at the National Center for Supercomputing
Applications through ACCESS allocations CIS250012, CIS250816, and CIS251188.

## License

The code is released under the MIT License ([LICENSE](LICENSE)). Vendored upstream code and
the pretrained initializations carry their own terms, listed in
[licenses/README.md](licenses/README.md).
