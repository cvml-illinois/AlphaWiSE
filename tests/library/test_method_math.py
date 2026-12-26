"""The arithmetic of the continual-learning methods, on toy tensors without training.

EWC's Fisher estimate and penalty against an independent computation of the same formula, at
settings given here; iCaRL's distillation term when it is switched on; and the stop on a phase
with no training triplet.

    python tests/library/test_method_math.py      (or: python -m pytest tests)
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import alphawise.train.__main__ as trainer  # noqa: E402
from alphawise.config import load  # noqa: E402
from alphawise.train.methods import EWCMethod, ICaRLMethod  # noqa: E402
from alphawise.train.methods.base import Batch, StepOutput  # noqa: E402
from support import (  # noqa: E402
    BATCH,
    SECOND_LIST,
    NoData,
    ToyBackbone,
    context,
    patched,
    toy_loader,
)

#: EWC's settings for this test, given here so the arithmetic is tested whatever a config holds.
EWC = {"scaling": 0.8, "fisher_batches": 64, "fisher_eps": 1e-3, "fisher_clamp_max": 1e4}
ICARL = {"distillation": True, "distill_lambda": 1.0, "distill_start_phase": 2}


def expected_fisher(model, loader, batches, eps, cap):
    """Sum over the first ``batches`` batches of the squared gradient of the batch-mean loss,
    over the per-rank batch size, plus eps, capped; in eval mode."""
    model.eval()
    params = dict(model.named_parameters())
    total = {name: torch.zeros_like(value) for name, value in params.items()}
    for count, (audio, image, text) in enumerate(loader):
        if count == batches:
            break
        indices = torch.arange(len(audio))
        _, loss = model(
            audio=torch.stack(audio), image=torch.stack(image), text=text, batch_indices=indices
        )
        for name, grad in zip(params, torch.autograd.grad(loss, list(params.values()))):
            total[name] += grad.square()
    model.train()
    return {name: (value / BATCH + eps).clamp(max=cap) for name, value in total.items()}


def test_ewc_fisher_and_penalty():
    settings = EWC
    # A loader shorter than fisher_batches (5 batches, as phase 6 has 47 per rank) and a
    # longer one (70 batches, of which 64 enter).
    for batches, used in ((5, 5), (70, 64)):
        model, loader = ToyBackbone(), toy_loader(batches)
        assert len(loader) == batches
        expected = expected_fisher(
            ToyBackbone(), loader, used, settings["fisher_eps"], settings["fisher_clamp_max"]
        )
        method = EWCMethod(**settings)
        model.train()
        with tempfile.TemporaryDirectory() as checkpoint_dir:
            method.before_phase(context(model, loader, checkpoint_dir=checkpoint_dir))
            assert not any(Path(checkpoint_dir).iterdir()), "the Fisher is not cached on disk"
        assert len(model.modes) == used and not any(model.modes), "estimate runs in eval mode"
        assert model.training, "the model's mode is restored"
        assert set(method.fisher) == set(expected)
        for name, value in expected.items():
            assert torch.allclose(method.fisher[name], value, rtol=1e-5, atol=1e-8), name
        assert float(method.fisher["offset"]) == settings["fisher_clamp_max"], "the cap binds"

        # The penalty is scaling * sum F (theta - anchor)^2, without a factor 1/2.
        shifts = {name: 0.01 * (index + 1) for index, name in enumerate(expected)}
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                parameter.add_(shifts[name])
        penalty = float(method.loss_terms(context(model), None, None)["ewc_penalty"].detach())
        target = settings["scaling"] * sum(
            float((expected[name] * shifts[name] ** 2).sum()) for name in expected
        )
        assert abs(penalty - target) <= 1e-5 * target, (penalty, target)


def test_icarl_distillation_when_switched_on():
    settings = ICARL
    model = ToyBackbone()
    batch = Batch.collate(next(iter(toy_loader(1))), "cpu")
    (features, logits), loss = model(**batch.as_kwargs())
    out = StepOutput(features=features, logits=logits, loss=loss)
    method = ICaRLMethod(**settings)
    method.before_phase(context(model, phase=1))
    assert method.teacher is None, "no teacher before distill_start_phase"
    method.before_phase(context(model, phase=2))
    terms = method.loss_terms(None, batch, out)
    expected = settings["distill_lambda"] * F.binary_cross_entropy_with_logits(
        logits[0], torch.sigmoid(logits[0].detach())
    )
    assert set(terms) == {"distill_loss"} and torch.allclose(terms["distill_loss"], expected)
    assert float(terms["distill_loss"].detach()) > 0


def test_empty_phase_stops():
    """A phase with no training triplet stops with a message, not inside the DataLoader."""
    cfg = load(env={}, cli_overrides={"data.train_clips": SECOND_LIST})
    with patched(trainer, ContinualAudioSet=lambda *a, **k: NoData()):
        try:
            trainer.phase_loader(cfg, 3, "forward", None)
        except SystemExit as stop:
            message = str(stop)
        else:
            raise AssertionError("an empty phase must stop the run")
    assert message.startswith("phase 3: no training triplet found"), message
    for key in ("data.train.img_root", "data.train.wav_root"):
        assert str(Path(cfg[key])) in message, (key, message)
    assert SECOND_LIST in message and message.endswith(
        "To draw from every clip found instead, pass --set data.train_clips=null."
    ), message


if __name__ == "__main__":
    test_ewc_fisher_and_penalty()
    test_icarl_distillation_when_switched_on()
    test_empty_phase_stops()
    print(
        "method arithmetic OK: EWC's Fisher and penalty on a 5- and a 70-batch loader, "
        "iCaRL's distillation term when switched on, an empty phase stops"
    )
