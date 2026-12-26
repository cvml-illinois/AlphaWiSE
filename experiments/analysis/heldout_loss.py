"""Loss of registered checkpoints on the fitting set and on held-out clips of the same classes (Table 16).

For each phase, two sets are cached under deterministic transforms:
the fitting set of the paper's protocol (the exemplar memory plus the seeded class-balanced draw of
the current phase) and a held-out set that holds, for every clip of the fitting set whose class
still has one, another training clip of the same class that no fit of the memory sweep saw. The
sweep covers the exemplar budgets of ``--budgets``, by default those of Table 15, and the budget of
the config, ``fusion.data.memory_size``. A class whose unseen clips the sweep has used up
contributes none, so the held-out set can be smaller than the fitting set. Every checkpoint is
scored on both with the loss of Eq. 3, so the difference between the two columns separates fitting
the memory from generalizing beyond it.

    python experiments/analysis/heldout_loss.py \\
        --config experiments/analysis/configs/registry.yaml --config configs/fusion/normal_ewc.yaml \\
        --method ewc --method wiseft_n_ewc --method alphawise_n_ewc \\
        --out results/analysis/heldout/heldout_n_ewc.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from barrier import checkpoint_forward, score  # noqa: E402

from alphawise.config import load, overrides_from_cli  # noqa: E402
from alphawise.data.audioset import (  # noqa: E402
    Corpus,
    audio_transforms,
    build_exemplars,
    collate_batch,
    image_transforms,
    load_triple,
    phase_label_ids,
)
from alphawise.data.fusion_memory import FusionMemoryAudioSet, draw_current_phase  # noqa: E402
from alphawise.data.roots import DataRoots  # noqa: E402
from alphawise.eval.runner import check_entry_template, registry_entry, resolve_checkpoint  # noqa: E402
from alphawise.fusion.fit import check_fusion_config  # noqa: E402
from alphawise.models.factory import build_audioclip  # noqa: E402
from alphawise.naming import SET_HELP  # noqa: E402
from alphawise.utils.checks import (  # noqa: E402
    ValueStop,
    add_overwrite_option,
    check_not_replacing,
    check_one_batch,
    check_whole_numbers,
    run_command,
)
from alphawise.utils.seed import seed_everything  # noqa: E402


class TripleList(Dataset):
    """A fixed list of triplets read with deterministic transforms."""

    def __init__(self, triples):
        self.triples = triples
        self.image_transforms = image_transforms()
        self.audio_transforms = audio_transforms(augment=False)

    def __getitem__(self, idx):
        return load_triple(self.triples[idx], self.image_transforms, self.audio_transforms)

    def __len__(self):
        return len(self.triples)


def fitting_triples(phase_triples, phase: int, memory_size: int, seed: int, balancing: bool):
    """Return the fitting set of one budget, in the order FusionMemoryAudioSet assembles it."""
    seed_everything(seed)
    previous = [phase_triples[i] for i in range(phase - 1, -1, -1)]
    exemplars = build_exemplars(previous, memory_size, balancing=balancing)
    current = draw_current_phase(
        phase_triples[phase], memory_size // phase, balanced=balancing and bool(exemplars)
    )
    return exemplars + current


def same_class_holdout(pool, reference, seen):
    """Return, for each clip of ``reference``, the next unseen clip of its primary label in sorted order.

    Walking the reference in order keeps the label sequence of the two sets aligned. A label whose
    unseen clips run out contributes nothing further, so the result can be shorter than
    ``reference``.
    """
    buckets = defaultdict(list)
    for triple in pool:
        if triple[0] not in seen:
            buckets[triple[2][0]].append(triple)
    for bucket in buckets.values():
        bucket.sort(key=str)
    cursor, used, held = Counter(), set(), []
    for triple in reference:
        label = triple[2][0]
        bucket = buckets[label]
        # A clip labeled in two phases is in two buckets but may enter the held-out set only once.
        while cursor[label] < len(bucket) and bucket[cursor[label]][0] in used:
            cursor[label] += 1
        if cursor[label] < len(bucket):
            held.append(bucket[cursor[label]])
            used.add(held[-1][0])
            cursor[label] += 1
    return held


def check_held_out_set(held, pool, seen, phase: int, budgets) -> None:
    """Raise a ``ValueStop`` if the held-out set is empty.

    The message explains that the fitting sets of the budgets leave no clip of the pool that has
    the primary label of a fitting clip.
    """
    if held:
        return
    clips = {t[0] for t in pool}
    raise ValueStop(
        f"phase {phase}: the held-out set is empty. The fitting sets of the budgets "
        f"{', '.join(map(str, budgets))} use {len(seen)} of the {len(clips)} clips of "
        f"phases 0 to {phase}, and a held-out clip has to be one of the other "
        f"{len(clips) - len(seen)} with the primary label of a fitting clip. Name smaller "
        f"budgets in --budgets, lower fusion.data.memory_size with "
        f"--set fusion.data.memory_size=<n>, or give the command a corpus with more clips "
        f"per class."
    )


def cache(triples, batch_size: int, workers: int, what: str):
    """Return the batches of ``triples``, with the last partial batch dropped.

    ``what`` names the set in the message of the check that the set gives at least one batch.
    """
    check_one_batch(
        len(triples),
        batch_size,
        what,
        "--batch-size",
        "it would give no batch",
        "lower --batch-size",
    )
    loader = DataLoader(
        TripleList(triples),
        batch_size=batch_size,
        shuffle=False,
        drop_last=True,
        collate_fn=collate_batch,
        num_workers=workers,
    )
    return [(torch.stack(a), torch.stack(i), list(t)) for a, i, t in loader]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", action="append", default=[], required=True)
    parser.add_argument("--method", action="append", required=True, help="registry key, repeatable")
    parser.add_argument("--phases", default="1,2,3,4,5,6,7")
    parser.add_argument(
        "--budgets",
        default="84,210,420,840,1680",
        help="comma-separated exemplar budgets whose fitting sets are "
        "excluded from the held-out set (default: %(default)s)",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--out", type=Path, required=True)
    add_overwrite_option(parser, "records of the losses")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help=SET_HELP)
    args = parser.parse_args(argv)
    check_not_replacing(
        args.out, args.overwrite, "the record of these losses", "write to another file with --out"
    )

    cfg = load(*args.config, cli_overrides=overrides_from_cli(args.set))
    check_fusion_config(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    order, seed = cfg["continual.class_order"], cfg["fusion.data.seed"]
    phases = check_whole_numbers(args.phases, "--phases")
    for method in args.method:
        check_entry_template(registry_entry(cfg, method, order), method, order, phases)
    reference_budget = cfg["fusion.data.memory_size"]
    balancing = cfg["fusion.data.balance_current"]
    budgets = sorted({int(b) for b in args.budgets.split(",")} | {reference_budget})
    workers = cfg["train.dataloader.num_workers"]
    roots = DataRoots.from_config(cfg, "train")

    corpus = Corpus.load(roots)
    label_phases = phase_label_ids(
        list(corpus.label_to_name),
        class_order=order,
        classes_per_phase=cfg["continual.classes_per_phase"],
        phase_classes=roots.phase_classes,
    )
    phase_triples = [corpus.triples(set(labels)) for labels in label_phases]

    results, checked = [], False
    for phase in phases:
        fit = fitting_triples(phase_triples, phase, reference_budget, seed, balancing)
        if not checked:
            # The helper must reproduce the dataset on which the fits were run.
            # Otherwise the "fitting set" column would be wrong.
            seed_everything(seed)
            official = FusionMemoryAudioSet(
                roots,
                phase,
                class_order=order,
                memory_size=reference_budget,
                balancing=balancing,
                classes_per_phase=cfg["continual.classes_per_phase"],
            ).samples
            # The check raises rather than asserts, so that it also runs under python -O.
            if [t[0] for t in fit] != [t[0] for t in official]:
                raise RuntimeError("fitting set differs from FusionMemoryAudioSet")
            checked = True
        seen = {
            t[0] for b in budgets for t in fitting_triples(phase_triples, phase, b, seed, balancing)
        }
        pool = [t for i in range(phase, -1, -1) for t in phase_triples[i]]
        held = same_class_holdout(pool, fit, seen)
        if {t[0] for t in held} & seen:
            raise RuntimeError(f"phase {phase}: the held-out set contains a clip of a fitting set")
        check_held_out_set(held, pool, seen, phase, budgets)
        sets = {
            "fit": cache(fit, args.batch_size, workers, f"phase {phase}: the fitting set"),
            "heldout": cache(held, args.batch_size, workers, f"phase {phase}: the held-out set"),
        }
        print(
            f"phase {phase}: {len(fit)} fitting clips, {len(held)} held-out clips, "
            f"{len(sets['fit'])} and {len(sets['heldout'])} batches of {args.batch_size}",
            flush=True,
        )

        row = {"phase": phase, "n_fit": len(fit), "n_heldout": len(held), "methods": {}}
        for method in args.method:
            path = resolve_checkpoint(registry_entry(cfg, method, order), phase)
            if path is None:
                print(f"phase {phase} {method}: no checkpoint, skipped", flush=True)
                continue
            net = build_audioclip(path).to(device).eval()
            row["methods"][method] = {
                name: score(checkpoint_forward(net), batches, device)
                for name, batches in sets.items()
            }
            losses = row["methods"][method]
            print(
                f"phase {phase} {method}: fit {losses['fit']['eq3_joint']:.4f} "
                f"heldout {losses['heldout']['eq3_joint']:.4f}",
                flush=True,
            )
            del net
            torch.cuda.empty_cache()
        results.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "class_order": order,
                "seed": seed,
                "reference_memory": reference_budget,
                "excluded_budgets": budgets,
                "batch_size": args.batch_size,
                "phases": results,
            },
            indent=1,
        )
    )
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    run_command(main)
