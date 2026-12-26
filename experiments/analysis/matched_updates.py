"""The coefficient fit at a smaller exemplar budget with the optimizer updates of the 840 fit (Table 15).

At a fixed number of epochs a smaller fitting set also means fewer optimizer updates, so a memory
sweep at the paper's 150 epochs varies two things at once. This script fits the pairing of a fusion
config at ``fusion.data.memory_size`` for exactly as many updates, phase by phase, as the fit at
``--reference-memory`` takes in ``fusion.fit.epochs`` epochs. Everything else is the protocol of
:mod:`alphawise.fusion.fit`: the same objective, optimizer, batch size, initialization, and seed.

    python experiments/analysis/matched_updates.py --config configs/fusion/normal_ewc.yaml \\
        --set fusion.data.memory_size=84 --out-dir checkpoints/memory_matched_n_ewc_m84_forward
"""

from __future__ import annotations

import argparse
import math
import sys
from itertools import islice
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Sampler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from alphawise.config import load, overrides_from_cli  # noqa: E402
from alphawise.data.audioset import collate_batch  # noqa: E402
from alphawise.data.fusion_memory import FusionMemoryAudioSet  # noqa: E402
from alphawise.data.roots import DataRoots  # noqa: E402
from alphawise.fusion.core import TensorWiseInterpolation  # noqa: E402
from alphawise.fusion.fit import (  # noqa: E402
    CoefficientFitter,
    check_distinct_endpoints,
    check_endpoints,
    check_fitting_set,
    check_fused_targets,
    check_fusion_config,
    endpoint_path,
)
from alphawise.naming import SET_HELP  # noqa: E402
from alphawise.utils.checks import (  # noqa: E402
    add_overwrite_option,
    check_one_batch,
    check_whole_numbers,
    run_command,
)
from alphawise.utils.paths import phase_dir  # noqa: E402
from alphawise.utils.seed import seed_everything, worker_init_fn  # noqa: E402

LOG_EVERY = 500


class ShuffledPasses(Sampler):
    """``passes`` reshuffled passes over ``size`` indices, each cut to whole batches, as one index stream.

    It yields what ``passes`` epochs of a shuffling loader with ``drop_last`` yield. One stream lets
    the workers prefetch across pass boundaries. With one or two batches per pass, a loader that is
    rebuilt every epoch gives work to only one or two workers and leaves the others idle.
    """

    def __init__(self, size: int, batch_size: int, passes: int):
        self.size, self.passes = size, passes
        self.kept = size // batch_size * batch_size

    def __iter__(self):
        for _ in range(self.passes):
            yield from torch.randperm(self.size)[: self.kept].tolist()

    def __len__(self):
        return self.passes * self.kept


def fit_phase(cfg, phase: int, reference_memory: int, out_dir: Path) -> None:
    source, fit = cfg["fusion.source"], cfg["fusion.fit"]
    un, reg = endpoint_path(source, "un", phase), endpoint_path(source, "reg", phase)
    model = TensorWiseInterpolation(
        un,
        reg,
        init_alpha=cfg["fusion.init_alpha"],
        expected_count=cfg.get("fusion.expected_coefficients"),
    )
    check_distinct_endpoints(model, un, reg)
    seed = seed_everything(cfg["fusion.data.seed"])
    dataset = FusionMemoryAudioSet(
        DataRoots.from_config(cfg, "train"),
        phase,
        class_order=cfg["continual.class_order"],
        memory_size=cfg["fusion.data.memory_size"],
        balancing=cfg["fusion.data.balance_current"],
        classes_per_phase=cfg["continual.classes_per_phase"],
    )
    batch_size = fit["batch_size"]
    check_fitting_set(dataset, phase, batch_size)
    # The fit to match takes whole batches of its own set too. Below one batch, it takes no update.
    check_one_batch(
        reference_memory + reference_memory // phase,
        batch_size,
        f"phase {phase}: the fitting set at --reference-memory {reference_memory}",
        "fusion.fit.batch_size",
        "there would be no update to match",
        "raise --reference-memory or lower the batch size",
    )
    updates = fit["epochs"] * ((reference_memory + reference_memory // phase) // batch_size)
    passes = math.ceil(updates / (len(dataset) // batch_size))
    print(
        f"phase {phase}: {len(dataset)} samples, {updates} updates in {passes} passes", flush=True
    )

    workers = cfg["train.dataloader.num_workers"]
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=ShuffledPasses(len(dataset), batch_size, passes),
        drop_last=True,
        collate_fn=collate_batch,
        num_workers=workers,
        pin_memory=True,
        worker_init_fn=worker_init_fn(seed),
    )
    fitter = CoefficientFitter(
        model,
        directions=fit["directions"],
        lr=fit["optimizer"]["lr"],
        loss_normalization=fit["loss_normalization"],
        audio_ttf_term=fit["audio_ttf_term"],
    )
    losses = []
    for step, batch in enumerate(islice(loader, updates), start=1):
        losses.append(fitter.step(batch))
        if step % LOG_EVERY == 0 or step == updates:
            window = losses[-LOG_EVERY:]
            print(f"  update {step}/{updates}  loss {sum(window) / len(window):.4f}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    torch.save(model.materialize(), out_dir / cfg["fusion.output.model_filename"])
    torch.save(
        {
            "beta": model.beta.state_dict(),
            "alphas": {k: float(v.detach()) for k, v in model.alphas().items()},
            "report": model.alpha_report(),
            "endpoints": {"plastic": source["un"]["method"], "stable": source["reg"]["method"]},
            "class_order": cfg["continual.class_order"],
            "objective": fit["directions"],
            "memory_size": cfg["fusion.data.memory_size"],
            "updates": updates,
            "reference_memory": reference_memory,
        },
        out_dir / cfg["fusion.output.alphas_filename"],
    )
    print(f"phase {phase}: wrote {out_dir}", flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", action="append", default=[], required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--reference-memory",
        type=int,
        default=840,
        help="exemplar budget whose update count per phase is matched (default: %(default)s)",
    )
    parser.add_argument(
        "--phases", help="comma-separated phases to fit (default: the list in the config)"
    )
    add_overwrite_option(parser, "fused checkpoints and coefficient files")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help=SET_HELP)
    args = parser.parse_args(argv)

    cfg = load(*args.config, cli_overrides=overrides_from_cli(args.set))
    check_fusion_config(cfg)
    phases = check_whole_numbers(args.phases, "--phases") if args.phases else cfg["fusion.phases"]
    check_endpoints(cfg, phases)
    check_fused_targets(cfg, args.out_dir, phases, args.overwrite)
    for phase in phases:
        fit_phase(cfg, phase, args.reference_memory, phase_dir(args.out_dir, phase))
    return 0


if __name__ == "__main__":
    run_command(main)
