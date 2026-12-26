"""FLOPs and step time of an inference pass, an endpoint training step and a coefficient-fitting step (Tables 17 and 18).

The script counts floating-point operations with PyTorch's ``FlopCounterMode`` on one batch of the
fitting set, for three passes of the backbone: the forward pass of one checkpoint (the inference
cost of an endpoint and of the materialized fused model alike, which share one architecture), its
forward and backward pass (one step of sequential fine-tuning), and the forward and backward pass of
the tensor-wise blend (one fitting step). The counter covers convolution, linear, matrix-product,
and attention operations and no element-wise ones, so the multiply-adds of the blend of Eq. 1 are
reported separately. The weight gradient of a grouped convolution is counted per group, whereas
PyTorch's own formula scores it as a dense convolution. Each pass is also timed on the device.

    python experiments/analysis/compute_cost.py --config configs/fusion/normal_ewc.yaml \\
        --phase 7 --out results/analysis/compute/flops.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode, conv_flop_count

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from barrier import cache_batches  # noqa: E402

from alphawise.config import load, overrides_from_cli  # noqa: E402
from alphawise.fusion.core import TensorWiseInterpolation  # noqa: E402
from alphawise.fusion.fit import check_endpoints, check_fusion_config, endpoint_path  # noqa: E402
from alphawise.models.factory import build_audioclip  # noqa: E402
from alphawise.naming import SET_HELP  # noqa: E402
from alphawise.utils.checks import (  # noqa: E402
    add_overwrite_option,
    check_not_replacing,
    run_command,
)


def conv_backward_flops(
    grad_out_shape,
    x_shape,
    w_shape,
    _bias,
    _stride,
    _padding,
    _dilation,
    transposed,
    _output_padding,
    groups,
    output_mask,
    out_shape,
) -> int:
    """Count the FLOPs of a convolution's backward pass.

    The count follows PyTorch's backward formula, except that the weight gradient of a grouped
    convolution is counted per group. The stock formula treats that gradient as a dense convolution
    between all input and all output channels, which overstates it by the number of groups. A
    32-group convolution of the audio encoder would count 34 forward costs for one forward and one
    backward pass instead of 3.
    """
    swap = lambda shape: [shape[1], shape[0]] + list(shape[2:])  # noqa: E731
    flops = 0
    if output_mask[0]:
        flops += conv_flop_count(grad_out_shape, w_shape, out_shape[0], not transposed)
    if output_mask[1]:
        dense = (
            conv_flop_count(swap(grad_out_shape), swap(x_shape), swap(out_shape[1]))
            if transposed
            else conv_flop_count(swap(x_shape), swap(grad_out_shape), swap(out_shape[1]))
        )
        flops += dense // groups
    return flops


def count_flops(step) -> tuple[int, dict]:
    """Return the total FLOPs of one call of ``step``.

    The second value is their split over the backbone's top-level modules.
    """
    with FlopCounterMode(
        display=False, custom_mapping={torch.ops.aten.convolution_backward: conv_backward_flops}
    ) as counter:
        step()
    by_module = {
        name: sum(ops.values())
        for name, ops in counter.get_flop_counts().items()
        if name.count(".") == 1
    }
    return counter.get_total_flops(), by_module


def seconds_per_call(step, device, repeats: int = 10) -> float:
    for _ in range(2):  # warm-up: cuDNN autotuning and lazy allocations
        step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - start) / repeats


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", action="append", default=[], required=True)
    parser.add_argument("--phase", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--out", type=Path, required=True)
    add_overwrite_option(parser, "records of a measurement")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help=SET_HELP)
    args = parser.parse_args(argv)
    check_not_replacing(
        args.out,
        args.overwrite,
        "the record of this measurement",
        "write to another file with --out",
    )

    cfg = load(*args.config, cli_overrides=overrides_from_cli(args.set))
    check_fusion_config(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source = cfg["fusion.source"]
    check_endpoints(cfg, [args.phase])
    un = endpoint_path(source, "un", args.phase)
    reg = endpoint_path(source, "reg", args.phase)

    audio, image, text = cache_batches(cfg, args.phase, args.batch_size)[0]
    audio, image = audio.to(device), image.to(device)
    idx = torch.arange(audio.shape[0], device=device)

    endpoint = build_audioclip(reg).to(device)
    blend = TensorWiseInterpolation(
        un,
        reg,
        init_alpha=0.5,
        device=device,
        expected_count=cfg.get("fusion.expected_coefficients"),
    )

    def forward():
        endpoint.eval()
        with torch.no_grad():
            endpoint(audio, image, text, idx)

    def train_step():
        endpoint.train()
        endpoint.zero_grad(set_to_none=True)
        _, loss = endpoint(audio, image, text, idx)
        loss.mean().backward()

    def fit_step():
        for logit in blend.beta.parameters():
            logit.grad = None
        _, loss = blend(audio, image, text, idx)
        loss.mean().backward()

    parameters = sum(p.numel() for p in endpoint.parameters())
    record = {
        "phase": args.phase,
        "batch_size": args.batch_size,
        "parameters": parameters,
        "tensors": len(blend.beta),
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        # Eq. 1 costs one multiply-add per parameter and endpoint, once per step, outside the
        # counter.
        "blend_multiply_adds_per_step": 2 * parameters,
        "passes": {},
    }
    for name, step in (("forward", forward), ("train_step", train_step), ("fit_step", fit_step)):
        flops, by_module = count_flops(step)
        record["passes"][name] = {
            "flops_per_triplet": flops / args.batch_size,
            "flops_by_module_per_triplet": {k: v / args.batch_size for k, v in by_module.items()},
            "seconds_per_step": seconds_per_call(step, device),
        }
        print(
            f"{name}: {flops / args.batch_size / 1e9:.2f} GFLOPs per triplet, "
            f"{record['passes'][name]['seconds_per_step'] * 1e3:.1f} ms per step of {args.batch_size}",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=1))
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    run_command(main)
