# Experiments

The `alphawise` package is the pipeline. It trains the continual-learning trajectories, fits
and materializes the interpolation, evaluates directed retrieval, and renders tables and
figures. The experiments of the paper are defined here, as thin drivers and configs over the
package, so the pipeline stays usable on its own and every reported number has a command
behind it.

- `paper/`: Tables 1 to 3 and Figures 3 to 5 as artifacts, ordered lists of package
  commands in `paper/artifacts/*.yaml`, run through
  `python experiments/paper/reproduce.py --artifact <name>`.
  `reproduce.py --list-artifacts` enumerates them, `--dry-run` prints the resolved
  commands, and `--verify` checks that each step wrote the files it declares.
- `analysis/`: the experiments of Sections 4.6 to 4.9 and Appendices F to K
  (coefficient granularity, merging rules, endpoint sensitivity, loss barriers, memory
  budget, held-out loss, compute), with the merging and learned-coefficient rows of
  Table 1 and the retrieval example of Appendix M. Its README maps every table and
  appendix to its commands and lists the scripts, among them `verify_theory.py` and
  `prove_theory.py`, the numerical and the symbolic check of the identities of
  Appendix F.2.
- Table 5 runs on the subpackages `alphawise/continual_cls` (CIFAR-100 and ImageNet-R on
  CLIP ViT-B/16 under MagMax's recipe) and `alphawise/continual_audio` (UrbanSound8K on the
  AudioCLIP audio and text encoders, with PACE's splits), with the CLIP components in
  `alphawise/continual_clip`. `bash scripts/run_continual_cls.sh cifar100` (or `imagenet_r`)
  and `bash scripts/run_continual_audio.sh urbansound8k` run each benchmark end to end.
  `python -m alphawise.continual_cls smoke` and `python -m alphawise.continual_audio smoke`
  are the offline checks. The ViT-L/14 runs fetch the backbone with
  `python scripts/fetch_assets.py ViT-L-14.pt` and pass
  `--set backbone_checkpoint=${ALPHAWISE_ASSETS:-assets}/ViT-L-14.pt`, as
  `scripts/run_continual_cls.sh` describes. The lower block of Table 5 quotes MagMax. The
  last section of this file describes the stages of a benchmark run.

Tables 1 to 3 and Figures 3 to 5 need the shared phase-0 bootstrap, the six trajectories,
the five fits of each main pairing (seeds 42 and 0 to 3), and the three fixed blends. The
commands of the top-level README train the bootstrap, N, and EWC and write the seed-42 fit of
N+EWC. The commands below produce the rest. On four GPUs, replace `python -m alphawise.train`
with `torchrun --standalone --nproc_per_node=4 -m alphawise.train`.

```bash
for m in lwf der icarl cclip; do
  python -m alphawise.train --method $m --class-order forward
done
for p in lwf icarl; do
  python -m alphawise.fusion.fit --config configs/fusion/normal_$p.yaml --out-dir checkpoints/alphawise_n_${p}_forward
done
for p in ewc lwf icarl; do
  for s in 0 1 2 3; do
    python -m alphawise.fusion.fit --config configs/fusion/normal_$p.yaml --set fusion.data.seed=$s \
      --out-dir checkpoints/alphawise_n_${p}_s${s}_forward
  done
  python -m alphawise.fusion.fit --config configs/fusion/wiseft_half.yaml --set fusion.source.reg.method=$p \
    --set "fusion.source.reg.root=\${checkpoints.registry.forward.$p.root}" --out-dir checkpoints/wiseft_n_${p}_forward
done
```

Everything runs from the repository root and resolves paths relative to it. The commands
import the package from the checkout, so they need only the dependencies of the
installation step. [data/README.md](../data/README.md) and
[checkpoints/README.md](../checkpoints/README.md) document the `ALPHAWISE_*` and
`AUDIOSET_*` environment variables for copies of data and checkpoints stored elsewhere.
The figure renderers need the `analysis` extra (`pip install -e ".[analysis]"`).

A method of your own enters the transfer measures and the retention figure through
`--method KEY` of `python -m alphawise.eval.transfer matrix` and
`python -m alphawise.analysis.curves`, which adds it to the paper's rows and series. For
Figure 4, `--classes` of `python -m alphawise.analysis.tsne` takes class names spelled as
in the ontology, separated by commas, so a name that contains a comma cannot be given.
The figure has seven colors and therefore shows at most seven classes.

## Where each number of the paper comes from

| Paper | Produced by |
|---|---|
| Figure 1 | a drawing. The retrieval outcomes of its query come from `analysis/retrieval_example.py` (Appendix M) |
| Figure 2 | a drawing of the method, with no generator |
| Figure 3 | `paper/artifacts/retention_curves.yaml`, 11 series from the curves CSV of `main_comparison` |
| Table 1 | `paper/artifacts/main_comparison.yaml`, all 19 rows. The checkpoints of the merging rows (7 to 10) and of the learned-coefficient rows (14 to 16) come from `analysis/` |
| Table 2 | `paper/artifacts/objective_ablation.yaml` |
| Table 3 | `paper/artifacts/transfer_metrics.yaml` |
| Table 4, Section 4.6 | `analysis/granularity.py`, the runner, and `barrier.py` |
| Table 5, Section 4.7, Appendix J | `scripts/run_continual_cls.sh` and `scripts/run_continual_audio.sh` |
| Sections 4.8 and 4.9 | the numbers of Tables 10, 12, 15, 16, 17, and 19, from `analysis/` |
| Figure 4 | `paper/artifacts/embedding_tsne.yaml` |
| Figure 5 | `paper/artifacts/coefficient_profile.yaml` |
| Tables 6 to 19, Appendices F to K | `analysis/`, one row per table in its README |

## The class-incremental benchmarks of Table 5

Each of the two scripts runs six stages in order: `train --method ft`,
`train --method ewc`, `merge`, `fit`, `evaluate`, and `summarize`. Each stage is also a
command of its own, for example
`python -m alphawise.continual_cls --config configs/continual_cls_cifar100.yaml merge`. Each
method is written by its own stage. `train` writes `ft` and `ewc`, `merge` writes `wiseft` and
`magmax`, and `fit` writes `alphawise`. The header of each script lists the backbone it needs
and the folders it reads under `data_root`. `--set data_root=<folder>` and
`--set output_root=<folder>` move the two roots.

A stage never replaces a checkpoint, an EWC state, a coefficient file, or a row of
`results.csv` without `--overwrite`, which follows the stage name
(`... train --method ft --overwrite`). `ALPHAWISE_OVERWRITE=1` turns the option on for
every stage, and `summarize` always writes `summary.md` anew. An interrupted stage
continues with `--tasks` and the tasks that are missing. Tasks are numbered from 1 to
`num_tasks`. `train --tasks` takes consecutive tasks, because each task starts from the
checkpoint of the task before it, while `merge`, `fit`, and `evaluate` take any list. An
EWC trajectory of the image benchmarks also needs `ewc_state.pth` of the task before it
and continues only under the `ewc_lambda` it was started with.

The first stage writes `class_order.json` into the output folder. `train`, `fit`, and
`evaluate` compare their own benchmark, seed, and the class names of each task with that
record and stop when they differ, so a run under another split goes to another `output_root`.
The record does not cover the training settings, such as `epochs`, `lr`, `batch_size`, and
`optimizer`, nor `ewc_lambda` of the audio benchmark. Keep them unchanged across the
stages of one output folder.

The image benchmarks accept `optimizer: adamw` or `sgd`, and the audio benchmark accepts
`adam` or `adamw`. The built-in defaults of the audio driver are not the settings of the
paper, which `--config configs/continual_audio_urbansound8k.yaml` supplies. Its MagMax
merge needs `init_checkpoint` to be the checkpoint from which both trajectories start. The
audio benchmark stops for a class count that is not a multiple of the classes per session, and
it reports in one line the clips of folds outside its two fold lists.

`python -m alphawise.continual_cls smoke` and `python -m alphawise.continual_audio smoke`
run on a generated corpus, write only into their own folders, and can be repeated any
number of times.
