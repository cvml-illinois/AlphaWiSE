# Experiments of Sections 4.6 to 4.9 and Appendices F to K

The scripts of this folder produce the granularity ablation, the merging rules, the
endpoint sensitivity, the robustness, held-out, and compute analyses, the merging and
learned-coefficient rows of Table 1, and the retrieval example of Appendix M. They run on
the `alphawise` package under the protocol of the paper (per-phase 79-class candidate
pools, phases 1 to 7, the fitting set and fit hyperparameters of Appendix D), so nothing
here is needed to use the pipeline.

Every command runs from the repository root. The inputs are the trajectories, the phase-0
bootstrap, the fixed blends, and the Table 1 fits produced by the commands in the top-level
README and in `experiments/README.md`, read through the checkpoint registry. Each fit or
merge below writes `checkpoints/<key>_<class order>`, the root of the registry key of the
same name in this folder's `configs/registry.yaml`, which loads on top of
`configs/checkpoints/registry_840.yaml`. `task_arithmetic.py` and `soup.py` write one
subdirectory per run under their `--out-dir`. Scores and losses go under `results/analysis/`.
The commands use the default roots. With `ALPHAWISE_CHECKPOINTS` set, pass every `--out-dir`
under that root instead.

A script that fits, merges, or scans never replaces its result without `--overwrite`. The
fits and the merges check every phase file before the first phase, so an interrupted run
continues with `--phases` and the phases that are missing. `--phases` takes whole numbers
separated by commas.

An endpoint of a fusion config and an entry of the registry may name its checkpoints by
`path`, a template in which `{phase}` stands for the phase number, instead of `root` and
`filename`. `--set fusion.source.un.path=...` and `--set fusion.source.reg.path=...` work on
the eight scripts that read `fusion.source` (`barrier.py`, `compute_cost.py`,
`fisher_merge.py`, `granularity.py`, `magmax.py`, `matched_updates.py`, `task_arithmetic.py`,
and `ties_merge.py`). A template without `{phase}` names one file, and a script stops when it
would read that file for more than one phase. When an endpoint names a registry entry that
declares `path` and sets no `path` of its own, these scripts stop and print the `--set` line
to add. `alpha_decomposition.py`, `retrieval_example.py`, `soup.py`, and `heldout_loss.py`
follow a registry entry that declares `path`.

Every evaluation uses the runner with this folder's registry, one CSV per call, and
`summarize.py evals` prints its Average and Last Phase cells:

```bash
python -m alphawise.eval.runner --config experiments/analysis/configs/registry.yaml \
  --method <key> [--method <key> ...] --class-order forward --pool per_phase --seed 42 \
  --out results/analysis/<name>.csv
python experiments/analysis/summarize.py evals results/analysis/<name>.csv
```

Every fitting-set loss of Tables 4, 8, 10, 11, and 14 comes from `barrier.py`. It scores the
global segment of a pairing and, with `--fused-dir`, any fused checkpoint on the same
batches. Batch size 128, `fusion.data.seed` 42, and the default loader workers keep the
batches identical across calls. `summarize.py barrier` prints the losses:

```bash
python experiments/analysis/barrier.py --config configs/fusion/normal_ewc.yaml \
  --phases 1,4,7 --fused-dir checkpoints/<key>_forward --out results/analysis/barrier_<key>.json
python experiments/analysis/summarize.py barrier results/analysis/barrier_<key>.json
```

## Producing the checkpoints

The commands below write every checkpoint this folder's registry names, except the two
Table 19 trajectories, whose training command follows the table of the next section. The
lines are independent of each other and can run in parallel.

```bash
# Table 1 merging rows, Tables 13 and 14
python experiments/analysis/task_arithmetic.py --config configs/fusion/normal_ewc.yaml --lambdas 0.25,0.75,1 --out-dir checkpoints/taskarith_n_ewc_forward
python experiments/analysis/ties_merge.py --config configs/fusion/normal_ewc.yaml --out-dir checkpoints/ties_n_ewc_forward
python experiments/analysis/fisher_merge.py --config configs/fusion/normal_ewc.yaml --out-dir checkpoints/fisher_n_ewc_forward
python experiments/analysis/magmax.py --config configs/fusion/normal_ewc.yaml --out-dir checkpoints/magmax_n_ewc_forward
python experiments/analysis/magmax.py --config configs/fusion/normal_ewc.yaml --trajectory --out-dir checkpoints/magmax_seq_n_forward
python experiments/analysis/soup.py --config configs/fusion/normal_ewc.yaml --out-dir checkpoints/soup_forward
# Table 1 learned-coefficient rows, Tables 4, 8, and 9
python experiments/analysis/granularity.py --config configs/fusion/normal_ewc.yaml --granularity global --out-dir checkpoints/wiseft_learned_n_ewc_forward
python experiments/analysis/granularity.py --config configs/fusion/normal_lwf.yaml --granularity global --out-dir checkpoints/wiseft_learned_n_lwf_forward
python experiments/analysis/granularity.py --config configs/fusion/normal_icarl.yaml --granularity global --out-dir checkpoints/wiseft_learned_n_icarl_forward
python experiments/analysis/granularity.py --config configs/fusion/normal_ewc.yaml --granularity type --out-dir checkpoints/granularity_type_forward
python experiments/analysis/granularity.py --config configs/fusion/normal_ewc.yaml --granularity layer --out-dir checkpoints/granularity_layer_forward
python experiments/analysis/granularity.py --config configs/fusion/normal_ewc.yaml --granularity element --out-dir checkpoints/granularity_element_forward
# Table 8, fixed global coefficients
python -m alphawise.fusion.fit --config configs/fusion/wiseft_half.yaml --set fusion.alpha=0.1 --out-dir checkpoints/grid_n_ewc_a01_forward
python -m alphawise.fusion.fit --config configs/fusion/wiseft_half.yaml --set fusion.alpha=0.2 --out-dir checkpoints/grid_n_ewc_a02_forward
python -m alphawise.fusion.fit --config configs/fusion/wiseft_half.yaml --set fusion.alpha=0.3 --out-dir checkpoints/grid_n_ewc_a03_forward
python -m alphawise.fusion.fit --config configs/fusion/wiseft_half.yaml --set fusion.alpha=0.4 --out-dir checkpoints/grid_n_ewc_a04_forward
python -m alphawise.fusion.fit --config configs/fusion/wiseft_half.yaml --set fusion.alpha=0.6 --out-dir checkpoints/grid_n_ewc_a06_forward
python -m alphawise.fusion.fit --config configs/fusion/wiseft_half.yaml --set fusion.alpha=0.7 --out-dir checkpoints/grid_n_ewc_a07_forward
python -m alphawise.fusion.fit --config configs/fusion/wiseft_half.yaml --set fusion.alpha=0.8 --out-dir checkpoints/grid_n_ewc_a08_forward
python -m alphawise.fusion.fit --config configs/fusion/wiseft_half.yaml --set fusion.alpha=0.9 --out-dir checkpoints/grid_n_ewc_a09_forward
# Tables 10 and 12, further pairings and the second fits of rule (iv)
python -m alphawise.fusion.fit --config experiments/analysis/configs/fusion/normal_der.yaml --out-dir checkpoints/alphawise_n_der_forward
python -m alphawise.fusion.fit --config experiments/analysis/configs/fusion/normal_cclip.yaml --out-dir checkpoints/alphawise_n_cclip_forward
python -m alphawise.fusion.fit --config experiments/analysis/configs/fusion/lwf_ewc.yaml --out-dir checkpoints/alphawise_lwf_ewc_forward
python -m alphawise.fusion.fit --config experiments/analysis/configs/fusion/normal_ewc_reverse.yaml --out-dir checkpoints/alphawise_n_ewc_reverse
python -m alphawise.fusion.fit --config configs/fusion/normal_ewc.yaml --set fusion.init_alpha=0.01 --out-dir checkpoints/alphawise_n_ewc_initreg_forward
python -m alphawise.fusion.fit --config configs/fusion/normal_icarl.yaml --set fusion.init_alpha=0.99 --out-dir checkpoints/alphawise_n_icarl_initn_forward
python -m alphawise.fusion.fit --config experiments/analysis/configs/fusion/normal_der.yaml --set fusion.init_alpha=0.99 --out-dir checkpoints/alphawise_n_der_initn_forward
python -m alphawise.fusion.fit --config experiments/analysis/configs/fusion/normal_cclip.yaml --set fusion.init_alpha=0.99 --out-dir checkpoints/alphawise_n_cclip_initn_forward
python -m alphawise.fusion.fit --config experiments/analysis/configs/fusion/lwf_ewc.yaml --set fusion.init_alpha=0.01 --out-dir checkpoints/alphawise_lwf_ewc_initreg_forward
python -m alphawise.fusion.fit --config experiments/analysis/configs/fusion/normal_ewc_reverse.yaml --set fusion.init_alpha=0.01 --out-dir checkpoints/alphawise_n_ewc_initreg_reverse
# Table 15, memory budgets at 150 epochs and with the updates of the 840 fit
python -m alphawise.fusion.fit --config configs/fusion/normal_ewc.yaml --set fusion.data.memory_size=84 --out-dir checkpoints/memory_n_ewc_m84_forward
python -m alphawise.fusion.fit --config configs/fusion/normal_ewc.yaml --set fusion.data.memory_size=210 --out-dir checkpoints/memory_n_ewc_m210_forward
python -m alphawise.fusion.fit --config configs/fusion/normal_ewc.yaml --set fusion.data.memory_size=420 --out-dir checkpoints/memory_n_ewc_m420_forward
python -m alphawise.fusion.fit --config configs/fusion/normal_ewc.yaml --set fusion.data.memory_size=1680 --out-dir checkpoints/memory_n_ewc_m1680_forward
python experiments/analysis/matched_updates.py --config configs/fusion/normal_ewc.yaml --set fusion.data.memory_size=84 --out-dir checkpoints/memory_matched_n_ewc_m84_forward
python experiments/analysis/matched_updates.py --config configs/fusion/normal_ewc.yaml --set fusion.data.memory_size=210 --out-dir checkpoints/memory_matched_n_ewc_m210_forward
python experiments/analysis/matched_updates.py --config configs/fusion/normal_ewc.yaml --set fusion.data.memory_size=420 --out-dir checkpoints/memory_matched_n_ewc_m420_forward
```

## Evaluating the checkpoints

Each table takes one runner call, and `summarize.py evals` then prints the Average and Last
Phase cells of every row. The rows of Table 1 and Table 9, and the fits from 0.5 of the three
main pairings in Table 12, are five-seed means read from the rendered Table 1.

```bash
# Table 4
python -m alphawise.eval.runner --config experiments/analysis/configs/registry.yaml --class-order forward --pool per_phase --seed 42 --out results/analysis/table4.csv --method ewc --method wiseft_n_ewc --method wiseft_learned_n_ewc --method granularity_type --method granularity_layer --method alphawise_n_ewc --method granularity_element
# Table 8
python -m alphawise.eval.runner --config experiments/analysis/configs/registry.yaml --class-order forward --pool per_phase --seed 42 --out results/analysis/table8.csv --method ewc --method grid_n_ewc_a01 --method grid_n_ewc_a02 --method grid_n_ewc_a03 --method grid_n_ewc_a04 --method wiseft_n_ewc --method grid_n_ewc_a06 --method grid_n_ewc_a07 --method grid_n_ewc_a08 --method grid_n_ewc_a09 --method wiseft_learned_n_ewc --method alphawise_n_ewc
# Table 12, forward and reverse blocks
python -m alphawise.eval.runner --config experiments/analysis/configs/registry.yaml --class-order forward --pool per_phase --seed 42 --out results/analysis/table12_forward.csv --method ewc --method alphawise_n_ewc_initreg --method lwf --method icarl --method alphawise_n_icarl_initn --method der --method alphawise_n_der --method alphawise_n_der_initn --method cclip --method alphawise_n_cclip --method alphawise_n_cclip_initn --method alphawise_lwf_ewc --method alphawise_lwf_ewc_initreg
python -m alphawise.eval.runner --config experiments/analysis/configs/registry.yaml --class-order reverse --pool per_phase --seed 42 --out results/analysis/table12_reverse.csv --method ewc --method alphawise_n_ewc --method alphawise_n_ewc_initreg
# Tables 13 and 14
python -m alphawise.eval.runner --config experiments/analysis/configs/registry.yaml --class-order forward --pool per_phase --seed 42 --out results/analysis/tables13_14.csv --method ewc --method magmax_n_ewc --method fisher_n_ewc --method magmax_seq_n --method taskarith_n_ewc_l025 --method wiseft_n_ewc --method taskarith_n_ewc_l075 --method taskarith_n_ewc_l1 --method ties_n_ewc --method soup_uniform6 --method soup_greedy6
# Table 15
python -m alphawise.eval.runner --config experiments/analysis/configs/registry.yaml --class-order forward --pool per_phase --seed 42 --out results/analysis/table15.csv --method ewc --method memory_n_ewc_m84 --method memory_n_ewc_m210 --method memory_n_ewc_m420 --method alphawise_n_ewc --method memory_n_ewc_m1680 --method memory_matched_n_ewc_m84 --method memory_matched_n_ewc_m210 --method memory_matched_n_ewc_m420
# Table 19, after the training loop below
python -m alphawise.eval.runner --config experiments/analysis/configs/registry.yaml --class-order forward --pool per_phase --seed 42 --out results/analysis/table19.csv --method budget_ewc_e30 --method budget_ewc_e64
python experiments/analysis/summarize.py evals results/analysis/table*.csv
```

## What each table needs

| Paper | Numbers |
|---|---|
| Table 1, rows 7 to 10 and 14 to 16 | rendered by `python experiments/paper/reproduce.py --artifact main_comparison` once the checkpoints above exist (keys `taskarith_n_ewc_l075`, `ties_n_ewc`, `fisher_n_ewc`, `magmax_n_ewc`, `wiseft_learned_n_*`; the fixed blends `wiseft_n_*` come from `experiments/README.md`) |
| Table 4 (Section 4.6) | evaluation of `ewc`, `wiseft_n_ewc`, `wiseft_learned_n_ewc`, `granularity_type`, `granularity_layer`, `alphawise_n_ewc` (the seed-42 refit), and `granularity_element`. L at phase 7: `barrier.py --phases 7 --fused-dir` of each fit, written to a file of its own (`--out results/analysis/table4_barrier_<key>.json`) so that it does not meet the scan of phases 1, 4, and 7 of the same fit, and the grid points a = 0 and 0.5 of the N+EWC scan for the first two rows |
| Table 6 (Appendix F.3) | `alpha_decomposition.py --method alphawise_n_ewc`, `alphawise_n_lwf`, and `alphawise_n_icarl`, the last line of each |
| Table 7 (Appendix F.3) | `coefficient_agreement.py --ref checkpoints/alphawise_n_<pair>_forward checkpoints/alphawise_n_<pair>_s0_forward` for each main pairing: the reference lines give the tensors per type and the mean coefficient per type |
| Appendix F.1, F.2, F.3, and G.6 text | `verify_theory.py` checks Propositions 1 and 2 on 50 random instances and the gradient of Eq. 4. The `gradients_at_half` entry of each scan JSON of `barrier.py` holds, per tensor, the derivative of Eq. 4 at a = 0.5, the norms of the endpoint difference and of the stability endpoint, the type, and the encoder, from which the relative differences by type, the opposite-sign share, and the relative parameter distances are computed. The `pair_*` entries of its `grid` are the pair losses along the segment, and the `report` entry of each `learned_alphas.pth` gives the smallest and largest coefficient |
| Table 8 (Appendix F.4) | evaluation of `ewc`, `grid_n_ewc_a01` to `grid_n_ewc_a09`, `wiseft_n_ewc`, and `wiseft_learned_n_ewc`; L at phase 7 is the `grid` of the phase-7 N+EWC scan |
| Table 9 (Appendix F.4) | rows of the rendered Table 1 |
| Tables 10 and 11 (Appendix G.2) | `barrier.py --phases 1,4,7` with the overlay of each pairing (`configs/fusion/normal_ewc.yaml`, `normal_lwf.yaml`, `normal_icarl.yaml`, and this folder's `configs/fusion/normal_der.yaml`, `lwf_ewc.yaml`, `normal_cclip.yaml`, `normal_ewc_reverse.yaml`) and `--fused-dir` the fit of that pairing from 0.5. The rows marked with a star pass the rule (iv) refit instead, and the N+DER refit is scanned at `--phases 7` only. Table 11 is the `grid` of the phase-7 N+EWC scan |
| Table 12 (Appendix G.4) | evaluation of `ewc`, `lwf`, `icarl`, `der`, `cclip`, and of every fit of the pairings, with `--class-order reverse` for `ewc`, `alphawise_n_ewc`, and `alphawise_n_ewc_initreg` of the reverse block; the rows of the three main pairings fitted from 0.5 are the five-seed means of Table 1 |
| Table 13 (Appendix H) | evaluation of `ewc`, `magmax_n_ewc`, `fisher_n_ewc`, `magmax_seq_n` |
| Table 14 (Appendix H) | evaluation of `taskarith_n_ewc_l025`, `wiseft_n_ewc` (lambda 0.5), `taskarith_n_ewc_l075`, `taskarith_n_ewc_l1`, `ties_n_ewc`, `soup_uniform6`, `soup_greedy6`; the loss columns are `barrier.py --phases 1,4,7 --fused-dir` of each merge, and `checkpoints/soup_forward/soups.json` holds the greedy selection and the loss of every candidate average for the phases of the call that wrote it, so run `soup.py` on all phases in one call |
| Appendix H, TIES scaling scan | the loop below; `summarize.py barrier` prints the mean fused loss over phases 1, 4, and 7 of each scaling |
| Table 15 (Section 4.8, Appendix I.2) | evaluation of the seven memory fits and `alphawise_n_ewc` (the 840 row); `coefficient_agreement.py --ref checkpoints/alphawise_n_ewc_forward` followed by the seven run directories gives r (Pearson, mean over phases) and the two alpha-bar columns (`weights` and `norm_bias`). The updates column is the sum over phases 1 to 7 of 150 * floor((m + m // p) / 64), which `matched_updates.py` prints per phase |
| Appendix I.2 text | evaluate `alphawise_n_ewc` and `memory_n_ewc_m1680` into a CSV each, then `seed_variance.py --bootstrap <CSV of the bootstrap> --group m840 <first CSV> --group m1680 <second CSV>` prints their last-phase R@1 and backward transfer |
| Table 16 (Section 4.8, Appendix I.3) | `heldout_loss.py --config experiments/analysis/configs/registry.yaml --config configs/fusion/normal_ewc.yaml --method ewc --method wiseft_n_ewc --method wiseft_learned_n_ewc --method granularity_layer --method alphawise_n_ewc --method granularity_element --method alphawise_n_ewc_initreg --method memory_n_ewc_m84 --method memory_n_ewc_m210 --method memory_n_ewc_m420 --method memory_n_ewc_m1680 --method memory_matched_n_ewc_m84 --method memory_matched_n_ewc_m210 --method memory_matched_n_ewc_m420 --out results/analysis/heldout_n_ewc.json`, the mean over phases of each `eq3_joint` loss |
| Appendix I.1 | the standard deviations are the std lines of the rendered Tables 1 to 3; `coefficient_agreement.py --ref checkpoints/alphawise_n_<pair>_forward` followed by `checkpoints/alphawise_n_<pair>_s0_forward` to `_s3_forward` gives the correlations, the absolute differences, and the means by type |
| Tables 17 and 18 (Appendix K.1) | `compute_cost.py --config configs/fusion/normal_ewc.yaml --phase 7 --out results/analysis/compute/flops.json` on the GPU to be measured, then the arithmetic below |
| Table 19 (Appendix K.2) | evaluation of `budget_ewc_e30` and `budget_ewc_e64` after the training loop below; GPU hours by the arithmetic below; the AlphaWiSE row is the rendered Table 1 row |
| Appendix K.3 | arithmetic on tensor counts: the backbone has 499 parameter tensors (`alphawise.models.factory.NUM_COEFFICIENTS`), 152 of them in the image encoder (names that start with `visual.`), and the image encoder of ViT-L/14 has 296; 499 - 152 + 296 = 643, and 643 / 1,680 = 0.38 and 643 / 960 = 0.67 coefficients per triplet |
| Figure 1 (Appendix M) | `retrieval_example.py --config experiments/paper/artifacts/main_comparison.yaml --method normal --method ewc --method wiseft_n_ewc --method alphawise_n_ewc --train-phase 7 --yt=G4fTKotMoWI --out results/analysis/retrieval_example.json`; `--search` ranks every clip in the pools of `--phases` by how cleanly it separates the fused model from the single checkpoints |

The rows named "reference fit" in Tables 4 and 8, the row "AlphaWiSE (N+EWC), learned
tensor-wise" of Table 13, the row "tensor-wise fit" of Table 14, and the learned column of
the unstarred N+EWC, N+LwF, and N+iCaRL rows of Table 10 score fits of the three main
pairings obtained with the original implementation (Appendix D).
The commands above score the seed-42 fits of this repository in their place. For N+EWC, the
two agree to 0.0003 R@1 and 0.0002 mAP in every average cell (Appendix I.1) and to 0.002
nats in the fitting-set loss at phases 1, 4, and 7 (Table 4 prints 0.92 and 0.93 at phase 7).

TIES-Merging scaling scan of Appendix H (scaling 1 is `ties_n_ewc`):

```bash
for s in 0.5 0.75 1.25 1.5 1.75 2; do
  python experiments/analysis/ties_merge.py --config configs/fusion/normal_ewc.yaml \
    --phases 1,4,7 --scaling $s --out-dir checkpoints/ties_scan_n_ewc_forward/scaling_$s
  python experiments/analysis/barrier.py --config configs/fusion/normal_ewc.yaml \
    --phases 1,4,7 --alphas 0 --fused-dir checkpoints/ties_scan_n_ewc_forward/scaling_$s \
    --out results/analysis/ties/barrier_ties_s${s}_n_ewc.json
done
python experiments/analysis/barrier.py --config configs/fusion/normal_ewc.yaml \
  --phases 1,4,7 --alphas 0 --fused-dir checkpoints/ties_n_ewc_forward \
  --out results/analysis/ties/barrier_ties_n_ewc.json
python experiments/analysis/summarize.py barrier results/analysis/ties/barrier_ties*_n_ewc.json
```

The loop below trains the two runs of Table 19, a single EWC run at 64 epochs per phase and
its 30-epoch control, each in its own checkpoint root with the bootstrap pinned to the shared
one, on four GPUs (`train.batch_size` 192 is the global batch). The decay is stretched to
0.96^(30/64) so that both runs end at the same learning rate. The defaults of
`configs/method/ewc.yaml` and `configs/base.yaml` are the settings of the paper's EWC
endpoint:

```bash
for e in 30 64; do
  gamma=$(python -c "print(0.96 ** (30 / $e))")
  torchrun --standalone --nproc_per_node=4 -m alphawise.train --method ewc --class-order forward \
    --seed 42 --checkpoint-root checkpoints/budget_ewc_e$e --set paths.bootstrap_root=checkpoints/bootstrap \
    --set train.epochs=$e --set train.scheduler.gamma=$gamma
done
```

## Arithmetic behind Tables 17 to 19

No script prints these numbers. They combine three measured quantities of
`compute_cost.py` (per triplet `flops_per_triplet` of `train_step`, `fit_step`, and
`forward`, and `seconds_per_step` for a batch of 64) with the sample counts of the runs:

- Samples seen by a trajectory: 30 epochs * the sum over phases 1 to 7 of floor(n_p / 192)
  optimizer updates, times 192, with n_p the training triplets of phase p that the trainer
  prints (187,210, 34,102, 27,340, 41,408, 14,873, 9,028, and 28,150): 53,370 updates and
  10.25 million samples. EWC adds its Fisher batches, at most 64 per rank and phase on four
  ranks of 48 (47 at phase 6, whose loader holds 47 batches per rank), 0.08 million samples
  counted at the cost of a training step. The 64-epoch run of Table 19 takes 64 epochs in
  place of 30.
- Samples seen by the fit: 150 epochs * the sum over phases of floor((840 + 840 // p) / 64)
  updates, times 64: 18,450 updates and 1.18 million samples.
- Floating-point operations (FLOPs): samples seen * `flops_per_triplet` of `train_step`
  (endpoints) or `fit_step` (fit); LwF adds its teacher's forward passes, samples seen *
  `flops_per_triplet` of `forward`.
- GPU hours: samples seen / 64 * `seconds_per_step` of the matching pass / 3600, with the
  teacher's forward pass of LwF at the `seconds_per_step` of `forward`. The shares and ratios
  of Tables 17 and 18 divide these hours.

## Scripts

| Script | Produces |
|---|---|
| `granularity.py` | fits with tied coefficients: global (`wiseft_learned_*`), type, layer, tensor, element |
| `groups.py` | the 40 layer groups of Appendix F.5 and the six tensor types of Table 7 (imported by the others) |
| `task_arithmetic.py`, `ties_merge.py`, `fisher_merge.py`, `magmax.py`, `soup.py` | the merging rules of Table 1 and Appendix H |
| `state_dicts.py` | checkpoint and bootstrap reading shared by the merges (imported) |
| `matched_updates.py` | memory-budget fits with the optimizer updates of the 840 fit |
| `barrier.py` | fitting-set losses along the global segment and of fused checkpoints |
| `heldout_loss.py` | losses on the fitting set and on held-out clips. `--budgets` and `fusion.data.memory_size` decide the sizes of the fitting sets. A held-out clip is a clip of phases 0 to the scored phase that no fitting set uses and that carries the primary label of a fitting clip |
| `alpha_decomposition.py`, `coefficient_agreement.py` | statistics of learned coefficients |
| `seed_variance.py` | Table 1 and Table 3 numbers of single-method CSVs, with mean and spread over a group |
| `compute_cost.py` | FLOPs and step times |
| `verify_theory.py` | the numerical check of Appendix F.2 |
| `prove_theory.py` | the symbolic check with SymPy (`make proof`). It proves the identities of Propositions 1 and 2 and of Eq. 4 at fixed small sizes. At any size, it proves Eq. 7 and, for a diagonal curvature matrix, the identities of one group of tensors. It computes no inequality |
| `summarize.py` | the printers used above |
| `retrieval_example.py` | the retrieval outcomes of Figure 1 |
