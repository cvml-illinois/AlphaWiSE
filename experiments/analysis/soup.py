"""Model soups over the phase-p checkpoints of Table 1: the uniform and the greedy recipe (Table 14).

Every trajectory of Table 1 of the paper (N, EWC, LwF, iCaRL, DER, and C-CLIP) descends from the
same phase-0 checkpoint, so their phase-p checkpoints can be averaged tensor by tensor (Wortsman
et al., 2022). The uniform soup is the plain average of all of them. The greedy soup orders the
checkpoints by their fitting-set loss, starts from the best one, and adds each next checkpoint to
the running average only if the loss of the new average does not increase (the greedy soup of
Wortsman et al. with the fitting loss of the phase as the held-out score). Both soups are written
as fused runs in the layout the evaluation registry expects, plus a JSON record of the losses and
selections.

    python experiments/analysis/soup.py --config configs/fusion/normal_ewc.yaml \\
        --methods normal,ewc,lwf,icarl,der,cclip --out-dir checkpoints/soup_forward
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from barrier import cache_batches, checkpoint_forward, score  # noqa: E402
from state_dicts import load_state_dict  # noqa: E402

from alphawise.config import load, overrides_from_cli  # noqa: E402
from alphawise.eval.runner import check_entry_template, registry_entry, resolve_checkpoint  # noqa: E402
from alphawise.fusion.fit import check_fused_targets, check_fusion_config  # noqa: E402
from alphawise.models.factory import build_audioclip  # noqa: E402
from alphawise.naming import SET_HELP  # noqa: E402
from alphawise.utils.checks import (  # noqa: E402
    FileNotFoundStop,
    add_overwrite_option,
    check_not_replacing,
    check_whole_numbers,
    run_command,
)
from alphawise.utils.paths import phase_dir  # noqa: E402


#: The two fused runs a call writes under its --out-dir, and the record of their losses.
RECIPES = ("uniform", "greedy")
RECORD = "soups.json"


def average(states: list[dict]) -> dict:
    out = {}
    for key, value in states[0].items():
        if value.dtype.is_floating_point and all(key in s for s in states):
            out[key] = (sum(s[key].float() for s in states) / len(states)).to(value.dtype)
        else:
            out[key] = value.clone()
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", action="append", default=[], required=True)
    parser.add_argument("--methods", default="normal,ewc,lwf,icarl,der,cclip")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--phases",
        help="comma-separated phases whose checkpoints are averaged "
        "(default: the list in the config)",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    add_overwrite_option(parser, "soups and their record")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help=SET_HELP)
    args = parser.parse_args(argv)

    cfg = load(*args.config, cli_overrides=overrides_from_cli(args.set))
    check_fusion_config(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    order = cfg["continual.class_order"]
    methods = args.methods.split(",")
    phases = check_whole_numbers(args.phases, "--phases") if args.phases else cfg["fusion.phases"]
    filename = cfg["fusion.output.model_filename"]
    record = {"methods": methods, "phases": []}
    for m in methods:
        check_entry_template(registry_entry(cfg, m, order), m, order, phases)
    # One record holds every phase of a call, so a second call into the folder would replace it.
    check_not_replacing(
        args.out_dir / RECORD,
        args.overwrite,
        "the record of the soups",
        "write this run to another folder (--out-dir)",
    )
    for name in RECIPES:
        check_fused_targets(cfg, args.out_dir / name, phases, args.overwrite, coefficients=False)
    for phase in phases:
        paths = {m: resolve_checkpoint(registry_entry(cfg, m, order), phase) for m in methods}
        missing = [m for m, p in paths.items() if p is None]
        if missing:
            raise FileNotFoundStop(
                f"phase {phase}: no checkpoint for {missing}. Train that phase of each of these "
                f"runs first, or leave them out of --methods or the phase out of --phases."
            )
        states = {m: load_state_dict(p) for m, p in paths.items()}
        batches = cache_batches(cfg, phase, args.batch_size)
        net = build_audioclip(paths[methods[0]]).to(device).eval()

        # net is bound whenever loss_of runs and is deleted at the end of the loop body. ruff
        # checks the body of loss_of after that del and reports net as undefined, so both uses
        # carry a noqa.
        def loss_of(state: dict) -> float:
            net.load_state_dict(state, strict=True)  # noqa: F821
            return score(checkpoint_forward(net), batches, device)["eq3_joint"]  # noqa: F821

        losses = {m: loss_of(states[m]) for m in methods}
        ranked = sorted(methods, key=losses.get)
        soup, current = [ranked[0]], losses[ranked[0]]
        trace = []
        for m in ranked[1:]:
            candidate = loss_of(average([states[x] for x in soup + [m]]))
            accepted = candidate <= current
            trace.append({"candidate": m, "loss": candidate, "accepted": accepted})
            if accepted:
                soup.append(m)
                current = candidate
        uniform = average([states[m] for m in methods])
        uniform_loss = loss_of(uniform)
        greedy = average([states[m] for m in soup])
        for name, state in zip(RECIPES, (uniform, greedy)):
            out = phase_dir(args.out_dir / name, phase)
            out.mkdir(parents=True, exist_ok=True)
            torch.save({k: v.cpu() for k, v in state.items()}, out / filename)
        record["phases"].append(
            {
                "phase": phase,
                "endpoint_loss": losses,
                "uniform_loss": uniform_loss,
                "greedy": soup,
                "greedy_loss": current,
                "trace": trace,
            }
        )
        print(
            f"phase {phase}: endpoints {', '.join(f'{m} {losses[m]:.2f}' for m in ranked)} | "
            f"uniform {uniform_loss:.2f} | greedy {soup} {current:.2f}",
            flush=True,
        )
        del net
        torch.cuda.empty_cache()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / RECORD).write_text(json.dumps(record, indent=1))
    return 0


if __name__ == "__main__":
    run_command(main)
