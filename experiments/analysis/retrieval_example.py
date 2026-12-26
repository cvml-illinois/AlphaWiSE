"""Top-k retrieval results of named clips under registered checkpoints (Figure 1, Appendix M).

The script produces qualitative material for the figures. Every requested clip is a query in
the candidate pool of its own incremental phase (the per-phase protocol of the paper), ranked
in all four audio/image directions against that pool. Text candidates are the pool's class
names, and image and audio candidates are every clip of the pool (the query's own clip
included).

    python experiments/analysis/retrieval_example.py \\
        --config experiments/paper/artifacts/main_comparison.yaml \\
        --method normal --method ewc --method alphawise_n_ewc --train-phase 7 \\
        --yt=-8cgbhIR_pw --yt=-A1o1Egi20c \\
        --out results/analysis/retrieval_example.json

YouTube ids may start with a dash, so pass them as ``--yt=<id>``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from alphawise.config import load, overrides_from_cli  # noqa: E402
from alphawise.data.audioset import collate_batch, extract_yt_id  # noqa: E402
from alphawise.eval.retrieval import class_text_embeddings, encode_queries  # noqa: E402
from alphawise.eval.runner import (  # noqa: E402
    EvalSettings,
    check_entry_template,
    load_checkpoint,
    phase_datasets,
    registry_entry,
    resolve_checkpoint,
)
from alphawise.naming import SET_HELP  # noqa: E402
from alphawise.utils.checks import (  # noqa: E402
    FileNotFoundStop,
    ValueStop,
    add_overwrite_option,
    check_not_replacing,
    check_whole_numbers,
    run_command,
)

DIRECTIONS = {
    "a2t": ("audio", "text"),
    "a2i": ("audio", "image"),
    "i2t": ("image", "text"),
    "i2a": ("image", "audio"),
}


class IndexedDataset(torch.utils.data.Dataset):
    """The phase dataset with the sample index appended, so decode failures cannot misalign rows."""

    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        wav, image, text = self.base[index]
        return wav, image, text, index


def locate(datasets, yt_ids):
    """Return the (phase, sample index) of each clip.

    The phase is the first incremental phase whose pool holds the clip.
    """
    found = {}
    for phase in sorted(k for k in datasets if k > 0):
        for index, (image, _, _) in enumerate(datasets[phase].samples):
            yt = extract_yt_id(image)
            if yt in yt_ids and yt not in found:
                found[yt] = (phase, index)
    return found


@torch.no_grad()
def encode_pool(models, dataset, settings, device):
    """Encode one candidate pool with every model.

    For each model, the function returns the unit-norm audio and image embeddings of every
    clip of the pool plus its class-text bank. It also returns one row per clip with its index,
    YouTube id, and labels. The pool is decoded once and passed through every loaded model,
    since decoding the clips, not the forward passes, is what an evaluation pass spends its
    time on.
    """
    loader = DataLoader(
        IndexedDataset(dataset),
        batch_size=settings.batch_size,
        shuffle=False,
        collate_fn=collate_batch,
        num_workers=settings.num_workers,
    )
    parts = {key: {"audio": [], "image": []} for key in models}
    rows = []
    for wav, img, text, indices in loader:
        wav_t, img_t = torch.stack(wav).to(device), torch.stack(img).to(device)
        for key, model in models.items():
            a, _ = encode_queries(model, wav_t, "audio")
            i, _ = encode_queries(model, img_t, "image")
            parts[key]["audio"].append(normalize(a, dim=-1))
            parts[key]["image"].append(normalize(i, dim=-1))
        rows.extend(
            {"index": int(k), "yt": extract_yt_id(dataset.samples[k][0]), "labels": list(t)}
            for k, t in zip(indices, text)
        )
    banks = {
        key: {
            "audio": torch.cat(p["audio"]),
            "image": torch.cat(p["image"]),
            "text": normalize(class_text_embeddings(models[key], dataset).squeeze(0), dim=-1),
        }
        for key, p in parts.items()
    }
    return banks, rows


def rank(query, bank, k):
    scores = bank @ query
    order = scores.argsort(descending=True)
    return order.tolist(), [round(float(scores[j]), 4) for j in order[:k]]


def describe(order, scores, rows, dataset, labels, direction, k):
    """Return the top-k entries of one direction plus the rank of the first relevant candidate."""
    if DIRECTIONS[direction][1] == "text":
        names = [dataset.idx_to_class[j] for j in order]
        relevant = [r + 1 for r, name in enumerate(names) if name in labels]
        top = [{"class": name, "score": s} for name, s in zip(names[:k], scores)]
    else:
        relevant = [r + 1 for r, j in enumerate(order) if set(rows[j]["labels"]) & set(labels)]
        top = [
            {"yt": rows[j]["yt"], "labels": rows[j]["labels"], "score": s}
            for j, s in zip(order[:k], scores)
        ]
    return {"top": top, "first_relevant_rank": relevant[0] if relevant else None}


def _first_true(mask_sorted):
    """Return the 1-based rank of the first True per row of an (N, M) boolean tensor, or None."""
    has = mask_sorted.any(dim=1)
    first = mask_sorted.float().argmax(dim=1) + 1
    return [int(r) if h else None for r, h in zip(first.tolist(), has.tolist())]


@torch.no_grad()
def search_candidates(banks, rows, dataset, phase, keep):
    """Rank the clips of one pool by how cleanly they separate the fused model from the single checkpoints.

    For every clip and every loaded model, the audio query is ranked against the class
    prompts (A->T) and against every other clip's image (A->I, the query's own clip excluded),
    and the image query against the other clips' audio (I->A). The score of a clip adds one term
    for each condition that it meets: the fused model ranks a relevant item first in both A->T
    and A->I (the largest term), the sequential fine-tuning checkpoint does so in neither, the
    fixed blend does so in neither, the EWC checkpoint does not do so in A->I, and the fused
    model does so in I->A while the sequential fine-tuning checkpoint does not. A clip that
    meets none of these conditions is dropped, and the ``keep`` clips with the highest scores
    are returned. A high score marks the contrast that Figure 1 shows.
    """
    device = next(iter(banks.values()))["audio"].device
    classes = dataset.text_classes
    membership = torch.zeros(len(rows), len(classes), dtype=torch.bool, device=device)
    for n, r in enumerate(rows):
        for name in r["labels"]:
            membership[n, dataset.class_to_idx[name]] = True
    overlap = (membership.float() @ membership.float().T) > 0
    overlap.fill_diagonal_(False)
    eye = torch.eye(len(rows), dtype=torch.bool, device=device)

    per_model = {}
    for key, bank in banks.items():
        out = {}
        s = bank["audio"] @ bank["text"].T
        order = s.argsort(dim=1, descending=True)
        out["a2t_rank"] = _first_true(membership.gather(1, order))
        out["a2t_top1"] = [classes[j] for j in order[:, 0].tolist()]
        for name, src, dst in (("a2i", "audio", "image"), ("i2a", "image", "audio")):
            s = bank[src] @ bank[dst].T
            s.masked_fill_(eye, float("-inf"))
            order = s.argsort(dim=1, descending=True)
            out[f"{name}_rank"] = _first_true(overlap.gather(1, order))
            out[f"{name}_top1"] = order[:, 0].tolist()
        per_model[key] = out

    def model_key(prefix):
        return next((k for k in banks if k.startswith(prefix)), None)

    ours, normal, fixed, reg = (model_key(p) for p in SEARCH_ROLES)
    candidates = []
    for n, r in enumerate(rows):

        def correct(key, direction):
            return key is not None and per_model[key][f"{direction}_rank"][n] == 1

        score = 0.0
        if correct(ours, "a2t") and correct(ours, "a2i"):
            score += 4
        if normal and not correct(normal, "a2t") and not correct(normal, "a2i"):
            score += 2
        if fixed and not correct(fixed, "a2t") and not correct(fixed, "a2i"):
            score += 1
        if reg and not correct(reg, "a2i"):
            score += 1
        if correct(ours, "i2a") and normal and not correct(normal, "i2a"):
            score += 0.5
        if score == 0:
            continue
        detail = {"yt": r["yt"], "labels": r["labels"], "phase": phase, "score": score}
        for key, out in per_model.items():
            a2i, i2a = out["a2i_top1"][n], out["i2a_top1"][n]
            detail[key] = {
                "a2t_top1": out["a2t_top1"][n],
                "a2t_rank": out["a2t_rank"][n],
                "a2i_top1": rows[a2i]["yt"],
                "a2i_top1_labels": rows[a2i]["labels"],
                "a2i_rank": out["a2i_rank"][n],
                "i2a_top1": rows[i2a]["yt"],
                "i2a_top1_labels": rows[i2a]["labels"],
                "i2a_rank": out["i2a_rank"][n],
            }
        candidates.append(detail)
    candidates.sort(key=lambda d: (-d["score"], len(d["labels"])))
    return candidates[:keep]


#: The search finds its four models by the start of their registry keys: the fused model, the
#: plastic endpoint, the fixed blend, and the stability endpoint, in the order it reads them.
SEARCH_ROLES = ("alphawise", "normal", "wiseft", "ewc")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", action="append", default=[], required=True)
    parser.add_argument("--method", action="append", default=[], required=True)
    parser.add_argument("--class-order", default="forward")
    parser.add_argument("--train-phase", type=int, action="append", default=[])
    parser.add_argument("--yt", action="append", default=[])
    parser.add_argument(
        "--search",
        action="store_true",
        help="rank every clip in the pools of --phases by how cleanly it "
        "separates the fused model from the single checkpoints",
    )
    parser.add_argument(
        "--phases",
        default="1,2,3,4,5,6,7",
        help="comma-separated phases whose pools --search ranks (default: %(default)s)",
    )
    parser.add_argument(
        "--keep",
        type=int,
        default=40,
        help="number of candidates that --search keeps per pool (default: %(default)s)",
    )
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True)
    add_overwrite_option(parser, "records of the examples")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help=SET_HELP)
    args = parser.parse_args(argv)
    if not args.search and not args.yt:
        parser.error("give --yt=<id> (repeatable) or --search")
    if args.search and not any(method.startswith(SEARCH_ROLES) for method in args.method):
        raise ValueStop(
            f"--search scores a clip by which of its models are right, and it finds them by "
            f"the start of their registry keys: {', '.join(SEARCH_ROLES)}. None of --method "
            f"{' '.join(args.method)} starts with one of them, so no clip would score and no "
            f"candidate would be kept; name such keys, or drop --search and give --yt=<id>"
        )
    check_not_replacing(
        args.out, args.overwrite, "the record of these examples", "write to another file with --out"
    )

    cfg = load(*args.config, cli_overrides=overrides_from_cli(args.set))
    settings = EvalSettings.from_config(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets = phase_datasets(settings, args.class_order)
    located = locate(datasets, set(args.yt))
    missing = sorted(set(args.yt) - set(located))
    if missing:
        print(f"WARN: not in any task phase's eval pool: {missing}", flush=True)
    phases_needed = sorted({phase for phase, _ in located.values()})
    if args.search:
        asked = check_whole_numbers(args.phases, "--phases")
        phases_needed = sorted(set(phases_needed) | set(asked))
    print({yt: phase for yt, (phase, _) in located.items()}, flush=True)

    models = {}
    for method in args.method:
        entry = registry_entry(cfg, method, args.class_order)
        train_phases = args.train_phase or [max(entry.phases)]
        check_entry_template(entry, method, args.class_order, train_phases)
        for train_phase in train_phases:
            checkpoint = resolve_checkpoint(entry, train_phase)
            if checkpoint is None:
                raise FileNotFoundStop(
                    f"{method}: no phase-{train_phase} checkpoint under "
                    f"{entry.path or entry.root}. Train or fit that phase first, or name another "
                    f"one with --train-phase."
                )
            print(f"{method} @ phase {train_phase} <- {checkpoint}", flush=True)
            models[f"{method}@{train_phase}"] = load_checkpoint(checkpoint, device)

    results = {
        "class_order": args.class_order,
        "pool": settings.pool,
        "queries": {},
        "candidates": {},
    }
    for phase in phases_needed:
        dataset = datasets[phase]
        print(f"phase {phase}: encoding {len(dataset)} clips with {len(models)} models", flush=True)
        banks, rows = encode_pool(models, dataset, settings, device)
        if args.search:
            results["candidates"][phase] = search_candidates(banks, rows, dataset, phase, args.keep)
            print(f"phase {phase}: {len(results['candidates'][phase])} candidates kept", flush=True)
        row_of = {r["index"]: n for n, r in enumerate(rows)}
        for yt, (query_phase, index) in located.items():
            if query_phase != phase or index not in row_of:
                continue
            n = row_of[index]
            for key, bank in banks.items():
                out = {"phase": phase, "labels": rows[n]["labels"]}
                for direction, (src, dst) in DIRECTIONS.items():
                    order, scores = rank(bank[src][n], bank[dst], args.topk)
                    out[direction] = describe(
                        order, scores, rows, dataset, rows[n]["labels"], direction, args.topk
                    )
                results["queries"].setdefault(yt, {})[key] = out

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1))
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    run_command(main)
