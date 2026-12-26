"""Fitting the interpolation coefficients, which is the whole of AlphaWiSE's training.

Both endpoints stay frozen. The only tensors that receive gradients are the logits of
:class:`~alphawise.fusion.core.TensorWiseInterpolation`, one per parameter tensor (499 in the
shipped backbone), optimized on the exemplar memory plus a class-balanced current-phase draw
(see :mod:`alphawise.data.fusion_memory`) so that the fused model performs well in the
retrieval directions of ``fit.directions``.

The objective is the backbone's own loss on the fused model (the paper's Appendix D), the
contrastive loss the endpoints are trained with. Each modality pair the objective sees
contributes its two directed cross entropies, and the backbone divides their sum by
``factorial(k)``, ``k`` the number of pairs present. The joint objective is therefore the
mean of its six directed terms, and a pair-specific objective (``a2t``, ``i2a``, ``i2t``) is
the sum of its two. Whenever audio is part of the objective, the backbone adds the kernel-norm
penalty of the audio encoder's filter bank, its time-frequency term. Two settings name this
objective:

``loss_normalization``
    ``legacy_audioclip`` (the default) keeps the backbone's loss. ``paper_eq3`` multiplies
    the whole loss by ``factorial(k) / 2k``, so a pair-specific objective becomes the mean
    of its two directed terms, and the time-frequency penalty is scaled with it.

``audio_ttf_term``
    ``legacy`` is the only accepted value, because the backbone adds the time-frequency
    penalty whenever audio is present and has no switch for it.

    python -m alphawise.fusion.fit --config configs/fusion/normal_ewc.yaml \\
        --out-dir checkpoints/alphawise_n_ewc_forward
"""

from __future__ import annotations

import argparse
from math import factorial
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence, Sized

import torch
from torch import Tensor
from torch.utils.data import DataLoader

from ..config import Config, ConfigStop, load, overrides_from_cli
from ..data.audioset import clip_count, collate_batch
from ..data.fusion_memory import FusionMemoryAudioSet
from ..data.roots import DataRoots
from ..naming import SET_HELP
from ..utils import dist
from ..utils.checks import (
    FileNotFoundStop,
    RuntimeStop,
    ValueStop,
    add_overwrite_option,
    check_not_replacing,
    check_one_batch,
    check_whole_numbers,
    run_command,
)
from ..utils.paths import (
    check_location,
    check_phase_requests,
    check_phase_template,
    phase_checkpoint,
    phase_dir,
)
from ..utils.seed import seed_everything, worker_init_fn
from .blend import TensorWiseBlend
from .core import TensorWiseInterpolation

#: A direction is symmetric. ``a2t`` optimizes audio to text and text to audio together.
DIRECTIONS = {
    "joint": ("a", "i", "t"),
    "a2t": ("a", "t"),
    "i2a": ("i", "a"),
    "i2t": ("i", "t"),
}


def modality_mask(directions: str) -> tuple[bool, bool, bool]:
    """Return which of (audio, image, text) the objective sees."""
    if directions not in DIRECTIONS:
        raise ValueStop(f"directions must be one of {sorted(DIRECTIONS)}, got {directions!r}")
    selected = DIRECTIONS[directions]
    return ("a" in selected, "i" in selected, "t" in selected)


def rescale_loss(loss: Tensor, directions: str, normalization: str) -> Tensor:
    """Convert the backbone's normalization into the requested one.

    Each present modality pair contributes two directed cross entropies, so ``k`` pairs
    give ``2k`` of them. The backbone returns ``sum / factorial(k)``, their mean for the
    joint objective (``6/6``) and twice their mean for a single pair (``2/1``).
    ``paper_eq3`` rescales the returned loss by ``factorial(k) / 2k``, the time-frequency
    penalty included.
    """
    if normalization == "legacy_audioclip":
        return loss
    if normalization != "paper_eq3":
        raise ValueStop(
            f"unknown loss_normalization {normalization!r}, which has to be legacy_audioclip or "
            f"paper_eq3"
        )
    pairs = 3 if sum(modality_mask(directions)) == 3 else 1
    return loss * factorial(pairs) / (2 * pairs)


class CoefficientFitter:
    """Optimizes the logits of one phase's blend, one per parameter tensor."""

    def __init__(
        self,
        model: TensorWiseInterpolation,
        *,
        directions: str = "joint",
        lr: float = 1e-3,
        loss_normalization: str = "legacy_audioclip",
        audio_ttf_term: str = "legacy",
    ):
        if audio_ttf_term != "legacy":
            raise ValueStop(
                "audio_ttf_term has exactly one implemented value, 'legacy': the "
                "backbone adds its time-frequency term whenever audio is present and "
                f"exposes no switch. Got {audio_ttf_term!r}."
            )
        self.model = model
        self.directions = directions
        self.loss_normalization = loss_normalization
        self.audio_ttf_term = audio_ttf_term
        self.optimizer = torch.optim.Adam(model.beta.parameters(), lr=lr)
        self.uses_audio, self.uses_image, self.uses_text = modality_mask(directions)

    def step(self, batch: Sequence) -> float:
        """Take one optimizer step and return the loss it was taken on.

        Modalities outside the objective are passed as ``None`` rather than masked after
        the fact, so the backbone never computes the logits for a pair the objective does
        not include.
        """
        audio, image, text = batch
        stack = lambda field: torch.stack(  # noqa: E731
            [t if torch.is_tensor(t) else torch.as_tensor(t) for t in field]
        ).to(self.model.device)

        audio = stack(audio) if self.uses_audio else None
        image = stack(image) if self.uses_image else None
        text = text if self.uses_text else None
        indices = torch.arange(len(batch[0]), device=self.model.device)

        self.optimizer.zero_grad(set_to_none=True)
        _out, loss = self.model(audio, image, text, indices)
        loss = rescale_loss(loss.mean(), self.directions, self.loss_normalization)
        loss.backward()
        self.optimizer.step()
        return float(loss.detach())

    def run(self, loader: DataLoader, epochs: int) -> list[float]:
        """Fit for ``epochs`` epochs over ``loader`` and return the mean loss per epoch, so a
        caller can see whether fitting moved."""
        history = []
        for epoch in range(epochs):
            losses = [self.step(batch) for batch in loader]
            history.append(sum(losses) / max(1, len(losses)))
            if epoch % 10 == 0 or epoch == epochs - 1:
                print(f"  epoch {epoch + 1}/{epochs}  loss {history[-1]:.4f}", flush=True)
        return history


def endpoint_path(source: Mapping[str, Any], role: str, phase: int) -> Path:
    """Return the checkpoint of one endpoint of ``fusion.source`` at one phase.

    ``role`` is ``"un"`` or ``"reg"``. Every command that fuses two endpoints resolves them
    here. The endpoint's ``path``, a template in which ``{phase}`` stands for the phase number,
    takes precedence over the per-phase layout ``<root>/phase_<p>/<fusion.source.filename>``,
    and a null filename takes the highest ``model_weights_epoch_<N>.pth`` there
    (:func:`alphawise.utils.paths.phase_checkpoint`). An endpoint with neither ``root`` nor
    ``path`` raises a ``ValueStop``. A null filename that finds no file raises a
    ``FileNotFoundStop``, because the backbone built from no checkpoint is the pretrained one
    and the fit would silently fuse two untrained endpoints. A template whose file does not
    exist raises one as well, and the message names the key of the template.
    """
    root, path = source[role].get("root"), source[role].get("path")
    check_location(root, path, f"fusion.source.{role}")
    checkpoint = phase_checkpoint(root, phase, source["filename"], path)
    if checkpoint is None:
        raise FileNotFoundStop(
            f"no model_weights_epoch_<N>.pth found under {phase_dir(root, phase)}, where "
            f"fusion.source.filename: null takes the highest epoch. Train phase {phase} of that "
            f"run first, or pass --set fusion.source.{role}.root=<the run directory that holds "
            f"it>."
        )
    if path is not None and not checkpoint.is_file():
        raise FileNotFoundStop(
            f"fusion.source.{role}.path names {checkpoint} for phase {phase}, and that file was "
            f"not found. Train that phase first, or correct the path with --set "
            f"fusion.source.{role}.path=<path with {{phase}} for the phase number>."
        )
    return checkpoint


def check_registry_pairing(cfg: Config, role: str) -> None:
    """Raise a ``ValueStop`` if an endpoint of ``fusion.source`` is named after a registry entry
    that it would not follow.

    A shipped pairing reads ``fusion.source.<role>.root``, the run directory of the registry
    entry that ``fusion.source.<role>.method`` names. Once that entry declares its checkpoints
    by a ``path`` template, the evaluation reads the template while the endpoint would still
    read a run directory, so one method would silently be fused from one set of checkpoints
    and evaluated on another. A ``method`` that is not a key of the registry is the user's own
    label and passes.
    """
    endpoint = cfg["fusion.source"][role]
    key = f"checkpoints.registry.{cfg['continual.class_order']}.{endpoint['method']}"
    entry = cfg.get(key) or {}
    if entry.get("path") is not None and endpoint.get("path") is None:
        raise ValueStop(
            f"fusion.source.{role}.method names the registry entry {key}, which declares its "
            f"checkpoints by {key}.path ({entry['path']!r}), while fusion.source.{role}.path is "
            f"not set, so this command and the evaluation of that entry would read different "
            f"files; pass --set 'fusion.source.{role}.path=${{{key}.path}}' and the endpoint "
            f"follows the entry, or give fusion.source.{role}.method a name of its own when the "
            f"endpoint is another run"
        )


def check_fusion_config(cfg: Config) -> None:
    """Raise a ``ConfigStop`` if the configuration lacks the ``fusion`` block that
    ``fusion/_base.yaml`` declares. Every command that reads ``fusion.*`` runs this check
    before its first read."""
    if "fusion.fit" not in cfg:
        raise ConfigStop(
            "the configuration has no fusion.fit block, which fusion/_base.yaml declares. "
            "Start the config file that you pass to --config with includes: "
            "[fusion/_base.yaml]."
        )


def check_endpoints(
    cfg: Config, phases: Sequence[int], roles: Iterable[str] = ("un", "reg")
) -> None:
    """Run the checks of ``fusion.source`` that every command reading its endpoints runs once,
    before it reads one.

    ``phases`` are the phases at which the command reads the endpoints ``roles``. A
    ``ValueStop`` is raised when an endpoint's ``path`` names one file for several phases, and
    when an endpoint would not follow the registry entry it is named after
    (:func:`check_registry_pairing`).
    """
    for role in roles:
        check_phase_template(
            cfg["fusion.source"][role].get("path"), phases, f"fusion.source.{role}.path"
        )
        check_registry_pairing(cfg, role)


def check_fused_targets(
    cfg: Config,
    out_dir: str | Path,
    phases: Iterable[int],
    overwrite: bool,
    coefficients: bool = True,
) -> None:
    """Raise a ``FileExistsStop`` if a phase of ``phases`` would replace an existing result of
    the fused run under ``out_dir``, before the command works on its first phase.

    The results of a phase are its fused checkpoint and, for a command that writes one
    (``coefficients``), its coefficient file. A phase folder without them passes, so an
    interrupted run is continued by naming its missing phases, and a run directory that
    exists but is empty is no obstacle.
    """
    keys = {"fusion.output.model_filename": "fused checkpoint"}
    if coefficients:
        keys["fusion.output.alphas_filename"] = "coefficient file"
    for phase in phases:
        for key, what in keys.items():
            check_not_replacing(
                phase_dir(out_dir, phase) / cfg[key],
                overwrite,
                f"the phase-{phase} {what} of this run",
                "work only on the phases that have none (--phases), or write this run to "
                "another folder (--out-dir)",
            )


def check_fitting_set(
    dataset: Sized,
    phase: int,
    batch_size: int,
    batch_key: str = "fusion.fit.batch_size",
    effect: str = "no coefficient would move",
) -> None:
    """Raise a ``ValueStop`` if the fitting set of a phase holds fewer samples than one batch of
    a reader that drops the last partial batch, as every fit and every scan of the fitting set
    does.

    Such a reader gets no batch, so a fit would take no step and leave every coefficient
    at its start, and a scan would have nothing to average. ``batch_key`` names the setting
    that holds ``batch_size``, and ``effect`` says what would follow.
    """
    check_one_batch(
        len(dataset),
        batch_size,
        f"phase {phase}: the fitting set",
        batch_key,
        effect,
        "lower the batch size or raise fusion.data.memory_size",
    )


def endpoints_equal(model: TensorWiseBlend) -> bool:
    """Return whether the two endpoints of the blend ``model`` hold the same values in every
    parameter tensor."""
    return all(
        torch.equal(model.state_dict_un[name], model.state_dict_reg[name])
        for name, _ in model.base.named_parameters()
    )


def check_distinct_endpoints(model: TensorWiseInterpolation, un: Path, reg: Path) -> None:
    """Raise a ``ValueStop`` before a fit of ``model``, the blend of the checkpoints ``un`` and
    ``reg``, if the two hold the same values in every parameter tensor.

    Every blend of two equal endpoints is that one model, so the gradient of every
    coefficient is zero and the fit would return its start as if it had fitted. A fixed
    blend is not a fit and is not checked, so blending a model with itself is allowed.
    """
    if endpoints_equal(model):
        raise ValueStop(
            f"the two endpoints hold the same values in every parameter tensor ({un} and "
            f"{reg}), so every blend of them is that one model, no coefficient has a "
            f"gradient and nothing would be fitted; name two different runs in "
            f"fusion.source.un and fusion.source.reg"
        )


def fit_phase(
    cfg: Config, phase: int, out_dir: Path, *, device: str | torch.device | None = None
) -> Path:
    """Fit one phase, or fix it at ``fusion.alpha``, and write checkpoint plus coefficients."""
    if dist.is_distributed():
        raise RuntimeStop(
            "coefficient fitting is single process. The contrastive objective makes the "
            "batch size load bearing: split across ranks, every rank would hold fewer "
            "in-batch negatives than fusion.fit.batch_size."
        )

    fixed_alpha = cfg["fusion.alpha"]
    fit = cfg["fusion.fit"]
    if fixed_alpha is not None and fit["epochs"]:
        raise ValueStop(
            "fusion.alpha holds every coefficient at a constant, so there is nothing to "
            "fit; set fusion.fit.epochs to 0 or drop fusion.alpha"
        )
    if fixed_alpha is None and not fit["epochs"]:
        raise ValueStop(
            "a zero-epoch fit is the fixed-coefficient baseline; request it explicitly "
            "through fusion.alpha instead of relying on the initialization"
        )

    source = cfg["fusion.source"]
    un, reg = endpoint_path(source, "un", phase), endpoint_path(source, "reg", phase)
    model = TensorWiseInterpolation(
        un,
        reg,
        init_alpha=fixed_alpha if fixed_alpha is not None else cfg["fusion.init_alpha"],
        expected_count=cfg.get("fusion.expected_coefficients"),
        device=device,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    class_order = cfg["continual.class_order"]

    if fit["epochs"]:
        check_distinct_endpoints(model, un, reg)
        seed = seed_everything(cfg["fusion.data.seed"])
        dataset = FusionMemoryAudioSet(
            DataRoots.from_config(cfg, "train"),
            phase,
            class_order=class_order,
            memory_size=cfg["fusion.data.memory_size"],
            balancing=cfg["fusion.data.balance_current"],
            # This value must match the partition the endpoints were trained under. Otherwise the
            # fitting set covers different classes than the checkpoints being fused.
            classes_per_phase=cfg["continual.classes_per_phase"],
        )
        print(
            f"phase {phase}: {len(dataset.exemplars)} exemplars + "
            f"{len(dataset.current_phase)} current = {len(dataset)} samples "
            f"{clip_count(dataset)}",
            flush=True,
        )
        check_fitting_set(dataset, phase, fit["batch_size"])
        workers = cfg["train.dataloader.num_workers"]
        loader = DataLoader(
            dataset,
            batch_size=fit["batch_size"],
            shuffle=True,
            drop_last=True,
            collate_fn=collate_batch,
            num_workers=workers,
            pin_memory=True,
            persistent_workers=workers > 0,
            worker_init_fn=worker_init_fn(seed),
        )
        fitter = CoefficientFitter(
            model,
            directions=fit["directions"],
            lr=fit["optimizer"]["lr"],
            loss_normalization=fit["loss_normalization"],
            audio_ttf_term=fit["audio_ttf_term"],
        )
        fitter.run(loader, fit["epochs"])

    model.eval()
    fused = out_dir / cfg["fusion.output.model_filename"]
    torch.save(model.materialize(), fused)
    # The coefficient file is self-describing, so alpha_profile and any external reader get
    # the endpoints, the class order, and the objective without the producing config. A fixed
    # blend was never fitted, so its objective and memory size are None.
    torch.save(
        {
            "beta": model.beta.state_dict(),
            "alphas": {k: float(v.detach()) for k, v in model.alphas().items()},
            "report": model.alpha_report(),
            "endpoints": {"plastic": source["un"]["method"], "stable": source["reg"]["method"]},
            "class_order": class_order,
            "objective": fit["directions"] if fit["epochs"] else None,
            "memory_size": cfg["fusion.data.memory_size"] if fit["epochs"] else None,
        },
        out_dir / cfg["fusion.output.alphas_filename"],
    )
    print(f"phase {phase}: wrote {fused}", flush=True)
    return fused


def main(argv: list[str] | None = None) -> int:
    """Fit every phase named by the config or the command line, in order."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config",
        action="append",
        default=[],
        required=True,
        help="config overlay, repeatable; later overlays win",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="run directory; each phase writes into <out-dir>/phase_<n>",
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
    check_phase_requests(
        phases, cfg["continual.num_phases"], "--phases" if args.phases else "fusion.phases"
    )
    check_endpoints(cfg, phases)
    check_fused_targets(cfg, args.out_dir, phases, args.overwrite)
    for phase in phases:
        fit_phase(cfg, phase, phase_dir(args.out_dir, phase))
    return 0


if __name__ == "__main__":
    run_command(main)
