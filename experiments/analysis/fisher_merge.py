"""Fisher-weighted per-parameter merge of two endpoints, in the manner of CoFiMA (Tables 1 and 13).

Each endpoint's diagonal empirical Fisher information is estimated on the fitting set (the
mean squared gradient of the fitting loss over its batches), and every parameter is merged
as ``(F_un * theta_un + F_reg * theta_reg) / (F_un + F_reg)``. The data are used only to
estimate curvature. No coefficient is fitted to the retrieval objective, which makes this
merge the per-parameter, curvature-weighted counterpart of the learned tensor-wise
coefficients.

    python experiments/analysis/fisher_merge.py --config configs/fusion/normal_ewc.yaml \\
        --out-dir checkpoints/fisher_n_ewc_forward
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from barrier import cache_batches  # noqa: E402

from alphawise.config import load, overrides_from_cli  # noqa: E402
from alphawise.fusion.fit import (  # noqa: E402
    check_endpoints,
    check_fused_targets,
    check_fusion_config,
    endpoint_path,
)
from alphawise.models.factory import build_audioclip  # noqa: E402
from alphawise.naming import SET_HELP  # noqa: E402
from alphawise.utils.checks import (  # noqa: E402
    add_overwrite_option,
    check_whole_numbers,
    run_command,
)
from alphawise.utils.paths import phase_dir  # noqa: E402


def diagonal_fisher(checkpoint, batches, device) -> tuple[dict, dict]:
    """Return the per-parameter mean squared gradient of the fitting loss.

    The second value holds the parameters and buffers of the checkpoint.
    """
    net = build_audioclip(checkpoint).to(device)
    net.train(False)
    fisher = {name: torch.zeros_like(p) for name, p in net.named_parameters()}
    for audio, image, text in batches:
        net.zero_grad(set_to_none=True)
        idx = torch.arange(audio.shape[0], device=device)
        _, loss = net(audio.to(device), image.to(device), text, idx)
        (loss.mean() if loss.ndim > 0 else loss).backward()
        for name, p in net.named_parameters():
            if p.grad is not None:
                fisher[name] += p.grad.detach() ** 2 / len(batches)
    params = {name: p.detach().clone() for name, p in net.named_parameters()}
    buffers = {name: b.detach().clone() for name, b in net.named_buffers()}
    del net
    return fisher, {**params, **buffers}


def merge(un: dict, f_un: dict, reg: dict, f_reg: dict, eps: float = 1e-12) -> dict:
    out = {}
    for name, value in reg.items():
        if name not in f_un:  # buffers pass through from the stability endpoint
            out[name] = value.clone()
            continue
        w_un, w_reg = f_un[name] + eps, f_reg[name] + eps
        out[name] = (w_un * un[name] + w_reg * value) / (w_un + w_reg)
    return out


def plastic_share(f_un: dict, f_reg: dict) -> float:
    """Return the share of the entries at which the plastic endpoint has the larger Fisher value."""
    larger = sum(int((f_un[name] > f_reg[name]).sum()) for name in f_un)
    return larger / sum(values.numel() for values in f_un.values())


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", action="append", default=[], required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--phases", help="comma-separated phases to merge (default: the list in the config)"
    )
    parser.add_argument("--batch-size", type=int, default=128)
    add_overwrite_option(parser, "fused checkpoints")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help=SET_HELP)
    args = parser.parse_args(argv)

    cfg = load(*args.config, cli_overrides=overrides_from_cli(args.set))
    check_fusion_config(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source = cfg["fusion.source"]
    phases = check_whole_numbers(args.phases, "--phases") if args.phases else cfg["fusion.phases"]
    check_endpoints(cfg, phases)
    check_fused_targets(cfg, args.out_dir, phases, args.overwrite, coefficients=False)
    for phase in phases:
        batches = cache_batches(cfg, phase, args.batch_size)
        f_un, un = diagonal_fisher(endpoint_path(source, "un", phase), batches, device)
        f_reg, reg = diagonal_fisher(endpoint_path(source, "reg", phase), batches, device)
        merged = {k: v.cpu() for k, v in merge(un, f_un, reg, f_reg).items()}
        out = phase_dir(args.out_dir, phase)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(merged, out / cfg["fusion.output.model_filename"])
        share = plastic_share(f_un, f_reg)
        print(
            f"phase {phase}: wrote {out} (plastic endpoint dominates {share:.0%} of entries)",
            flush=True,
        )
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    run_command(main)
