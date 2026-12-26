"""Loss along the global interpolation segment between two endpoints, on the fitting set.

This script runs the barrier scan of Appendix G.2 (Tables 10 and 11). For the pairing named
by a fusion config and each requested phase, it caches the fitting set once (exemplar memory
plus the current-phase draw, in batches of 128 under ``fusion.data.seed``), evaluates the
blend ``a * theta_un + (1 - a) * theta_reg`` for a grid of global coefficients, and records
the backbone's own fitting loss together with the directed InfoNCE terms of Eq. 2 per
modality pair. A fused checkpoint passed as ``--fused-dir`` is scored on the same batches,
which gives the learned tensor-wise column of Table 10 and the loss columns of Tables 4, 8,
and 14. At ``a = 0.5``, the derivative of the loss with respect to the coefficient logit of
each tensor (Eq. 4) is also recorded. These are the derivatives behind the opposite-sign
share of Appendix F.3.

    python experiments/analysis/barrier.py --config configs/fusion/normal_ewc.yaml \\
        --phases 1,4,7 --fused-dir checkpoints/alphawise_n_ewc_forward \\
        --out results/analysis/barrier_normal_ewc.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from groups import branch_of, param_type  # noqa: E402

from alphawise.config import load, overrides_from_cli  # noqa: E402
from alphawise.data.audioset import collate_batch  # noqa: E402
from alphawise.data.fusion_memory import FusionMemoryAudioSet  # noqa: E402
from alphawise.data.roots import DataRoots  # noqa: E402
from alphawise.fusion.blend import decode_name  # noqa: E402
from alphawise.fusion.core import TensorWiseInterpolation  # noqa: E402
from alphawise.fusion.fit import (  # noqa: E402
    check_endpoints,
    check_fitting_set,
    check_fusion_config,
    endpoint_path,
)
from alphawise.models.factory import build_audioclip  # noqa: E402
from alphawise.naming import SET_HELP  # noqa: E402
from alphawise.utils.checks import (  # noqa: E402
    add_overwrite_option,
    check_not_replacing,
    check_whole_numbers,
    run_command,
)
from alphawise.utils.paths import phase_dir  # noqa: E402
from alphawise.utils.seed import seed_everything  # noqa: E402

DIRECTED = [("a", "t"), ("t", "a"), ("i", "a"), ("a", "i"), ("i", "t"), ("t", "i")]
SCALE_KEY = {
    frozenset("at"): "logit_scale_at",
    frozenset("ai"): "logit_scale_ai",
    frozenset("it"): "logit_scale",
}


def cache_batches(cfg, phase: int, batch_size: int):
    seed_everything(cfg["fusion.data.seed"])
    dataset = FusionMemoryAudioSet(
        DataRoots.from_config(cfg, "train"),
        phase,
        class_order=cfg["continual.class_order"],
        memory_size=cfg["fusion.data.memory_size"],
        balancing=cfg["fusion.data.balance_current"],
        classes_per_phase=cfg["continual.classes_per_phase"],
    )
    check_fitting_set(dataset, phase, batch_size, "--batch-size", "it would give no batch")
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=True,
        collate_fn=collate_batch,
        num_workers=cfg["train.dataloader.num_workers"],
    )
    batches = [(torch.stack(a), torch.stack(i), list(t)) for a, i, t in loader]
    print(
        f"phase {phase}: cached {len(batches)} batches of {batch_size} "
        f"from {len(dataset)} fitting samples",
        flush=True,
    )
    return batches


def scales_from(state) -> dict:
    return {
        k: torch.clamp(state[k].exp(), min=1.0, max=100.0)
        for k in ("logit_scale", "logit_scale_ai", "logit_scale_at")
    }


def directed_losses(feats, scales) -> dict:
    a, i, t = (F.normalize(x, dim=-1) for x in feats)
    emb = {"a": a, "i": i, "t": t}
    target = torch.arange(a.shape[0], device=a.device)
    return {
        f"{m}2{k}": F.cross_entropy(scales[SCALE_KEY[frozenset(m + k)]] * emb[m] @ emb[k].T, target)
        for m, k in DIRECTED
    }


@torch.no_grad()
def score(forward, batches, device) -> dict:
    """Return the mean losses of ``forward`` over the batches.

    ``forward(audio, image, text, idx) -> (output, loss, scales)`` evaluates one batch.
    """
    acc: dict = {}
    for audio, image, text in batches:
        idx = torch.arange(audio.shape[0], device=device)
        out, loss, scales = forward(audio.to(device), image.to(device), text, idx)
        losses = directed_losses(out[0], scales)
        losses["fit_loss"] = loss.mean() if loss.ndim > 0 else loss
        for k, v in losses.items():
            acc[k] = acc.get(k, 0.0) + float(v)
    out = {k: v / len(batches) for k, v in acc.items()}
    out["eq3_joint"] = sum(out[f"{m}2{k}"] for m, k in DIRECTED) / len(DIRECTED)
    for pair in ("at", "ai", "it"):
        m, k = pair
        out[f"pair_{pair}"] = 0.5 * (out[f"{m}2{k}"] + out[f"{k}2{m}"])
    return out


def set_global(model: TensorWiseInterpolation, a: float) -> None:
    logit = 40.0 if a >= 1 else (-40.0 if a <= 0 else math.log(a / (1 - a)))
    with torch.no_grad():
        for p in model.beta.parameters():
            p.fill_(logit)


def blended_forward(model):
    def fwd(audio, image, text, idx):
        blended = model.blended()
        out, loss = torch.func.functional_call(model.base, blended, (audio, image, text, idx))
        return out, loss, scales_from(blended)

    return fwd


def checkpoint_forward(net):
    params = dict(net.named_parameters())

    def fwd(audio, image, text, idx):
        out, loss = net(audio, image, text, idx)
        return out, loss, scales_from(params)

    return fwd


def gradients_at_half(model, batches, device) -> dict:
    """Return dL/dbeta_p at alpha = 0.5 for every tensor, averaged over the fitting set."""
    set_global(model, 0.5)
    for p in model.beta.parameters():
        p.grad = None
    for audio, image, text in batches:
        idx = torch.arange(audio.shape[0], device=device)
        _, loss = model(audio.to(device), image.to(device), text, idx)
        (loss.mean() / len(batches)).backward()
    un, reg = model.theta_un.state_dict(), model.theta_reg.state_dict()
    out = {}
    for key, p in model.beta.items():
        name = decode_name(key)
        delta = un[name].float() - reg[name].float()
        out[name] = {
            "dL_dbeta": float(p.grad) if p.grad is not None else 0.0,
            "delta_norm": float(delta.norm()),
            "reg_norm": float(reg[name].float().norm()),
            "numel": int(delta.numel()),
            "type": param_type(name),
            "branch": branch_of(name),
        }
        p.grad = None
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", action="append", default=[], required=True)
    parser.add_argument("--phases", default="1,4,7")
    parser.add_argument("--alphas", default="0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1")
    parser.add_argument(
        "--fused-dir",
        type=Path,
        help="run directory of a fused checkpoint to score on the same batches",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--out", type=Path, required=True)
    add_overwrite_option(parser, "records of a scan")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help=SET_HELP)
    args = parser.parse_args(argv)
    check_not_replacing(
        args.out, args.overwrite, "the record of this scan", "write to another file with --out"
    )

    cfg = load(*args.config, cli_overrides=overrides_from_cli(args.set))
    check_fusion_config(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source = cfg["fusion.source"]
    grid = [float(a) for a in args.alphas.split(",")]
    results = []
    phases = check_whole_numbers(args.phases, "--phases")
    check_endpoints(cfg, phases)
    for phase in phases:
        batches = cache_batches(cfg, phase, args.batch_size)
        un = endpoint_path(source, "un", phase)
        reg = endpoint_path(source, "reg", phase)
        model = TensorWiseInterpolation(
            un,
            reg,
            init_alpha=0.5,
            device=device,
            expected_count=cfg.get("fusion.expected_coefficients"),
        ).eval()
        rows = []
        for a in grid:
            set_global(model, a)
            row = {"alpha": a, **score(blended_forward(model), batches, device)}
            rows.append(row)
            print(
                f"phase {phase} a={a:.1f} joint={row['eq3_joint']:.4f} at={row['pair_at']:.4f} "
                f"ai={row['pair_ai']:.4f} it={row['pair_it']:.4f}",
                flush=True,
            )
        fused = None
        if args.fused_dir:
            path = phase_dir(args.fused_dir, phase) / cfg["fusion.output.model_filename"]
            net = build_audioclip(path).to(device).eval()
            fused = score(checkpoint_forward(net), batches, device)
            print(f"phase {phase} fused checkpoint: joint={fused['eq3_joint']:.4f}", flush=True)
            del net
        results.append(
            {
                "phase": phase,
                "endpoints": {"un": str(un), "reg": str(reg)},
                "n_batches": len(batches),
                "batch_size": args.batch_size,
                "grid": rows,
                "fused": fused,
                "gradients_at_half": gradients_at_half(model, batches, device),
            }
        )
        del model
        torch.cuda.empty_cache()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "pair": {"un": source["un"]["method"], "reg": source["reg"]["method"]},
                "class_order": cfg["continual.class_order"],
                "phases": results,
            },
            indent=1,
        )
    )
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    run_command(main)
