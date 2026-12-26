"""The training loop on a toy backbone (what it adds to the loss, when it calls a method, what it
writes, a start checkpoint that is named and is not a file), the arithmetic of LwF, DER and
C-CLIP against independent computations, the method registry against the shipped method
configs, and what the trainer hands to its data loader.

    python tests/library/test_train.py      (or: python -m pytest tests)
"""

import contextlib
import io
import math
import os
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import alphawise.train.__main__ as trainer  # noqa: E402
from alphawise.config import load  # noqa: E402
from alphawise.train.loop import (  # noqa: E402
    LoopConfig,
    _temperature_group,
    apply_freeze,
    build_optimizer,
    run_phase,
)
from alphawise.train.methods import (  # noqa: E402
    CCLIPMethod,
    DERMethod,
    EWCMethod,
    ICaRLMethod,
    LwFMethod,
    NormalMethod,
    build_method,
)
from alphawise.train.methods.base import Batch, ContinualMethod, StepOutput, freeze  # noqa: E402
from alphawise.train.methods.cclip import LoRALinear, apply_lora, ckc_loss, merge_lora  # noqa: E402
from alphawise.train.methods.der import contrastive_loss  # noqa: E402
from alphawise.utils import dist  # noqa: E402
from alphawise.utils.checks import ValueStop  # noqa: E402
from support import (  # noqa: E402
    NoData,
    ToyBackbone,
    class_clip,
    class_corpus,
    clip_ids,
    context,
    patched,
    raises,
    repository_stand_in,
    toy_loader,
)


def quiet(call):
    with contextlib.redirect_stdout(io.StringIO()):
        return call()


class Probe(ContinualMethod):
    """Adds a constant term and a term that nothing entered, a plain number, and records
    when the loop calls it."""

    name = "probe"

    def __init__(self):
        self.events, self.calls, self.modes = [], 0, []

    def before_phase(self, ctx):
        self.events.append(("before_phase", sorted(os.listdir(ctx.checkpoint_dir))))

    def loss_terms(self, ctx, batch, out):
        self.calls += 1
        self.modes.append(ctx.model.training)
        return {"extra": torch.full((), 5.0), "idle": 0.0}

    def before_save(self, ctx):
        self.events.append(("before_save", sorted(os.listdir(ctx.checkpoint_dir))))

    def after_phase(self, ctx):
        self.events.append(("after_phase", sorted(os.listdir(ctx.checkpoint_dir))))


class Headed(ContinualMethod):
    """Replaces the backbone's loss by the output of a module it owns."""

    name = "headed"
    uses_base_loss = False

    def before_phase(self, ctx):
        self.head = nn.Linear(1, 1, bias=False)
        nn.init.constant_(self.head.weight, 1.0)

    def modules(self):
        return {"head": self.head}

    def loss_terms(self, ctx, batch, out):
        return {"main": self.head(torch.ones(1, 1)).sum()}


def test_loop_on_a_toy_backbone():
    plain_sgd = dict(momentum=0.0, weight_decay=0.0, nesterov=False)
    with tempfile.TemporaryDirectory() as scratch:
        # Two epochs of two batches: the offset has gradient 1e3, the rate halves per epoch.
        model, probe = ToyBackbone(), Probe()
        config = LoopConfig(epochs=2, lr=1e-3, scheduler_gamma=0.5, **plain_sgd)
        result = quiet(
            lambda: run_phase(
                model,
                toy_loader(2),
                scratch,
                config=config,
                method=probe,
                phase=1,
                device="cpu",
                log=lambda *a: None,
            )
        )
        metrics = result["metrics"]
        assert probe.calls == 4 and all(probe.modes), "every batch of every epoch, in training mode"
        assert probe.events == [
            ("before_phase", []),
            ("before_save", []),
            ("after_phase", ["model_weights_epoch_2.pth"]),
        ], probe.events
        assert metrics["idle"] == 0.0, "a term that is a plain number is logged as it is"
        assert (
            metrics["extra"] == 5.0
            and abs(metrics["epoch_loss"] - metrics["base_loss"] - 5.0) < 1e-3
        ), "a method's terms are added to the backbone's loss"
        assert abs(model.offset.item() + 3.0) < 1e-4, model.offset.item()
        blob = torch.load(result["checkpoint"])
        assert (
            blob["epoch"] == 2
            and abs(blob["optimizer_state_dict"]["param_groups"][0]["lr"] - 2.5e-4) < 1e-12
        )
        assert set(blob) == {
            "epoch",
            "model_state_dict",
            "optimizer_state_dict",
            "scheduler_state_dict",
            "avg_epoch_loss",
        }

        # A phase starts from the checkpoint it is given.
        start = Path(scratch) / "start.pth"
        state = ToyBackbone().state_dict()
        state["offset"] = torch.tensor(7.0)
        torch.save({"model_state_dict": state}, start)
        resumed = quiet(
            lambda: run_phase(
                ToyBackbone(),
                toy_loader(1),
                scratch,
                config=LoopConfig(epochs=0),
                phase=2,
                resume_ckpt=str(start),
                device="cpu",
            )
        )
        assert float(torch.load(resumed["checkpoint"])["model_state_dict"]["offset"]) == 7.0

        # A module the method owns is optimized and saved, and a method that replaces the
        # backbone's loss trains on its own terms only.
        headed = Headed()
        config = LoopConfig(epochs=1, lr=0.1, **plain_sgd)
        result = quiet(
            lambda: run_phase(
                ToyBackbone(),
                toy_loader(2),
                scratch,
                config=config,
                method=headed,
                phase=3,
                device="cpu",
                log=lambda *a: None,
            )
        )
        assert abs(result["metrics"]["epoch_loss"] - 0.95) < 1e-5, result["metrics"]
        saved = torch.load(result["checkpoint"])["head_state_dict"]["weight"]
        assert abs(float(saved) - 0.8) < 1e-6
    assert DERMethod.uses_base_loss is False and DERMethod.needs_exemplar_flag is True


class Audio(nn.Module):
    def __init__(self):
        super().__init__()
        self.fbsp = nn.Linear(4, 4, bias=False)
        self.bn1 = nn.Linear(4, 4, bias=False)
        self.fc = nn.Linear(4, 3)

    def forward(self, x):
        return self.fc(self.bn1(self.fbsp(x)))


class Backbone(nn.Module):
    """Three encoders and three temperatures under the names the loop and the methods read."""

    embed_dim = 3

    def __init__(self, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.audio = Audio()
        self.visual = nn.Linear(4, 3)
        self.transformer = nn.Linear(4, 3)
        self.logit_scale = nn.Parameter(torch.zeros(()))
        self.logit_scale_ai = nn.Parameter(torch.zeros(()))
        self.logit_scale_at = nn.Parameter(torch.zeros(()))

    def forward(self, audio=None, image=None, text=None, batch_indices=None):
        tokens = torch.stack([torch.full((4,), float(index)) for index in range(len(text))])
        a = F.normalize(self.audio(audio), dim=-1)
        i = F.normalize(self.visual(image), dim=-1)
        t = F.normalize(self.transformer(tokens), dim=-1)
        logits = (
            self.logit_scale_ai.exp() * a @ i.T,
            self.logit_scale_at.exp() * a @ t.T,
            self.logit_scale.exp() * i @ t.T,
        )
        loss = sum(F.cross_entropy(pair, batch_indices) for pair in logits) / 3
        return ((a, i, t), logits), loss


def toy_batch(extra=()):
    generator = torch.Generator().manual_seed(5)
    return Batch(
        audio=torch.randn(4, 4, generator=generator),
        image=torch.randn(4, 4, generator=generator),
        text=[["a"], ["b"], ["c"], ["d"]],
        indices=torch.arange(4),
        extra=extra,
    )


def step(model, batch):
    (features, logits), loss = model(**batch.as_kwargs())
    return StepOutput(features=features, logits=logits, loss=loss)


def moved(model):
    """The same model after training has moved it: every weight shifted."""
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.3 * torch.randn_like(parameter))
    return model


def test_lwf_distillation_term():
    torch.manual_seed(1)
    model, batch = Backbone(), toy_batch()
    method = LwFMethod(distill_lambda=0.1, temperature=2.0)
    method.before_phase(context(model))
    assert method.teacher is not None and not method.teacher.training
    (_, teacher_logits), _ = method.teacher(**batch.as_kwargs())
    out = step(moved(model), batch)
    expected = 0.0
    for teacher, student in zip(teacher_logits, out.logits):
        target = F.softmax(teacher.detach() / 2.0, dim=-1)
        expected = expected - (target * F.log_softmax(student / 2.0, dim=-1)).sum(dim=-1).mean()
    terms = method.loss_terms(context(model), batch, out)
    assert set(terms) == {"lwf_loss"}
    assert torch.allclose(terms["lwf_loss"], 0.1 * 4.0 * expected, rtol=1e-5), (terms, expected)
    assert terms["lwf_loss"].item() > 0


def test_der_objective():
    e = math.e
    eye = torch.eye(3)
    assert (
        abs(float(contrastive_loss(eye, eye, eye, (1.0, 1.0, 1.0))) - 2 * math.log((e + 2) / e))
        < 1e-6
    )

    torch.manual_seed(2)
    model = Backbone()
    flags = [False, True, False, False]
    batch = toy_batch(extra=(flags,))
    method = DERMethod(lambda_aux=2.0, lambda_sparse=0.5)
    method.before_phase(context(model))
    assert set(method.modules()) == {"proj_head"}
    (old, _), _ = method.teacher(**batch.as_kwargs())
    out = step(moved(model), batch)
    # A head that returns the frozen half of each concatenated pair.
    with torch.no_grad():
        for layer in (method.proj_head.audio, method.proj_head.image, method.proj_head.text):
            layer.weight.copy_(torch.cat([torch.eye(3), torch.zeros(3, 3)], dim=1))
    # The temperatures of the model being trained, clamped as the backbone clamps them.
    scales = tuple(
        torch.clamp(scale.exp(), 1.0, 100.0)
        for scale in (model.logit_scale_ai, model.logit_scale_at, model.logit_scale)
    )
    terms = method.loss_terms(context(model), batch, out)
    assert set(terms) == {"main", "aux", "sparse"}
    assert torch.allclose(terms["main"], contrastive_loss(*old, scales), rtol=1e-5)
    current = torch.tensor([True, False, True, True])
    own = [F.normalize(value[current], dim=-1) for value in out.features]
    assert torch.allclose(terms["aux"], 2.0 * contrastive_loss(*own, scales), rtol=1e-5)
    sparse = model.audio.fc.weight.abs().mean() + model.audio.fc.bias.abs().mean()
    assert torch.allclose(terms["sparse"], 0.5 * sparse, rtol=1e-5)
    # Fewer than two samples of the current phase: no auxiliary term.
    alone = toy_batch(extra=([True, True, True, False],))
    assert set(method.loss_terms(context(model), alone, step(model, alone))) == {"main", "sparse"}


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.c_fc, self.c_proj = nn.Linear(3, 3), nn.Linear(3, 3)
        self.attn = nn.MultiheadAttention(3, 1)


class Wrapped(nn.Module):
    def __init__(self):
        super().__init__()
        self.block, self.fc, self.other = Block(), nn.Linear(3, 2), nn.Linear(3, 2)


def test_cclip_adapters_and_consolidation():
    base = nn.Linear(3, 2)
    before = base.weight.detach().clone()
    layer = LoRALinear(base, rank=2, lora_alpha=4, dropout=0.0)
    with torch.no_grad():
        layer.lora_A.fill_(1.0)
        layer.lora_B.fill_(1.0)
    x = torch.ones(1, 3)
    assert torch.allclose(layer(x) - base(x), torch.full((1, 2), 12.0)), (
        "x A^T B^T times alpha / rank"
    )
    layer.merge(0.5)
    assert torch.allclose(base.weight, before + 2.0), "B A times alpha / rank times merge_alpha"
    layer.merge(0.5)
    assert torch.allclose(base.weight, before + 2.0), "a second merge adds nothing"

    model = Wrapped()
    assert apply_lora(model, rank=2, lora_alpha=4, dropout=0.0) == 3
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert trainable == {
        f"{layer}.lora_{part}"
        for layer in ("block.c_fc", "block.c_proj", "fc")
        for part in ("A", "B")
    }
    assert (
        merge_lora(model, 0.5) == 3
        and type(model.fc) is nn.Linear
        and type(model.block.c_fc) is nn.Linear
    )

    features = (torch.eye(2), torch.eye(2), torch.eye(2))
    assert (
        abs(
            float(ckc_loss(features, features, nn.Identity(), tau=0.5))
            - math.log(1 + math.exp(-2.0))
        )
        < 1e-6
    )


def test_small_method_pieces():
    model = ToyBackbone()
    batch = Batch.collate(next(iter(toy_loader(1))), "cpu")
    (features, logits), loss = model(**batch.as_kwargs())
    out = StepOutput(features=features, logits=logits, loss=loss)
    icarl = ICaRLMethod(distillation=True, distill_lambda=0.5, distill_start_phase=1)
    icarl.before_phase(context(model, phase=1))
    expected = 0.5 * F.binary_cross_entropy_with_logits(
        logits[0], torch.sigmoid(logits[0].detach())
    )
    assert torch.allclose(icarl.loss_terms(None, batch, out)["distill_loss"], expected)

    partly = ToyBackbone()
    partly.image_proj.requires_grad_(False)
    ewc = EWCMethod()
    ewc.before_phase(context(partly, toy_loader(1)))
    assert set(ewc.anchor) == set(ewc.fisher) == {"audio_proj", "offset"}, (
        "a frozen tensor is not anchored"
    )

    teacher = freeze(nn.Linear(1, 1))
    assert not teacher.training and not any(p.requires_grad for p in teacher.parameters())


def test_registry_builds_every_shipped_method():
    classes = {
        "normal": NormalMethod,
        "ewc": EWCMethod,
        "lwf": LwFMethod,
        "icarl": ICaRLMethod,
        "der": DERMethod,
        "cclip": CCLIPMethod,
    }
    for name, expected in classes.items():
        cfg = load(f"method/{name}.yaml", env={})
        assert cfg["method.name"] == name
        method = build_method(name, **cfg.get(f"method.{name}", {}))
        assert type(method) is expected and method.name == name, name
    raises(
        ValueStop,
        lambda: build_method("nosuch"),
        "unknown method 'nosuch'",
        "registered methods are",
        "ewc",
        "in the method file",
    )


def test_loop_settings_from_the_configuration():
    base = LoopConfig.from_config(load(env={}))
    assert (
        base.epochs,
        base.optimizer,
        base.lr,
        base.momentum,
        base.weight_decay,
        base.nesterov,
        base.scheduler_gamma,
        base.scale_group_lr,
        base.freeze,
        base.seed,
    ) == (30, "sgd", 5e-5, 0.9, 5e-4, True, 0.96, None, "full", None)
    ewc = LoopConfig.from_config(
        load("method/ewc.yaml", env={}, cli_overrides={"train.optimizer.lr": 3e-4}), seed=5
    )
    assert (
        ewc.optimizer,
        ewc.lr,
        ewc.weight_decay,
        ewc.scale_group_lr,
        ewc.static_graph,
        ewc.seed,
    ) == ("adamw", 3e-4, 0.01, 1e-6, True, 5)
    assert (
        LoopConfig.from_config(
            load(env={}, cli_overrides={"train.freeze.partial_training": True})
        ).freeze
        == "partial"
    )
    assert (
        LoopConfig.from_config(
            load(env={}, cli_overrides={"train.freeze.text_freeze": True})
        ).freeze
        == "text"
    )

    model = Backbone()
    sgd = build_optimizer([{"params": list(model.parameters())}], base)
    assert isinstance(sgd, torch.optim.SGD)
    assert {key: sgd.defaults[key] for key in ("lr", "momentum", "weight_decay", "nesterov")} == {
        "lr": 5e-5,
        "momentum": 0.9,
        "weight_decay": 5e-4,
        "nesterov": True,
    }
    adamw = build_optimizer([{"params": list(model.parameters())}], ewc)
    assert isinstance(adamw, torch.optim.AdamW) and adamw.defaults["weight_decay"] == 0.01
    raises(
        ValueStop,
        lambda: build_optimizer([], LoopConfig(optimizer="rmsprop")),
        "train.optimizer.name is 'rmsprop'",
        "It must be one of adamw, sgd",
        "--set train.optimizer.name=adamw",
    )

    def trainable(policy):
        fresh = Backbone()
        apply_freeze(fresh, LoopConfig(freeze=policy))
        return {
            name.split(".")[0]
            for name, parameter in fresh.named_parameters()
            if parameter.requires_grad
        }

    everything = {
        "audio",
        "visual",
        "transformer",
        "logit_scale",
        "logit_scale_ai",
        "logit_scale_at",
    }
    assert trainable("full") == everything
    assert trainable("text") == everything - {"transformer"}
    assert trainable("partial") == {"audio", "logit_scale_ai", "logit_scale_at"}
    raises(
        ValueError,
        lambda: apply_freeze(Backbone(), LoopConfig(freeze="other")),
        "unknown freeze policy",
    )

    body, scales = _temperature_group(model, ewc)
    assert len(scales["params"]) == 3 and all(p.ndim == 0 for p in scales["params"])
    assert (scales["lr"], scales["weight_decay"], body["lr"]) == (1e-6, 0.0, 3e-4)


def test_trainer_hands_its_settings_to_the_loader():
    with tempfile.TemporaryDirectory() as scratch:
        roots = class_corpus(Path(scratch) / "corpus")
        overrides = {
            "data.train.img_root": str(roots.images),
            "data.train.wav_root": str(roots.wavs),
            "data.train.meta_csv": str(roots.meta_csv),
            "data.ontology": str(roots.ontology),
            "data.train_clips": None,
            "continual.classes_per_phase": 2,
            "continual.memory.size": 4,
            "train.batch_size": 12,
            "train.dataloader.num_workers": 0,
        }
        unbalanced = load(env={}, cli_overrides={**overrides, "continual.memory.balancing": False})
        dataset, loader, sampler = trainer.phase_loader(
            unbalanced, 2, "forward", 3, emit_exemplar_flag=True
        )
        assert clip_ids(dataset.exemplars) == [
            class_clip(2, 0),
            class_clip(2, 1),
            class_clip(0, 0),
            class_clip(0, 1),
        ]
        assert dataset._exemplar_images is not None, "the exemplar flag reaches the dataset"
        assert loader.batch_size == 12 and loader.drop_last and sampler is None
        assert isinstance(loader.sampler, torch.utils.data.RandomSampler)
        assert loader.worker_init_fn(1) is None, "the loader holds the per-worker function"
        seeded = random.random()
        random.seed(4)
        assert random.random() == seeded, "worker 1 of seed 3 is seeded with 4"

        balanced = load(env={}, cli_overrides={**overrides, "continual.memory.balancing": True})
        dataset, _, _ = trainer.phase_loader(balanced, 2, "forward", None)
        assert clip_ids(dataset.exemplars) == [
            class_clip(2, 0),
            class_clip(2, 1),
            class_clip(3, 0),
            class_clip(3, 1),
        ]
        assert dataset._exemplar_images is None

        with patched(dist, world_size=lambda: 4):
            _, loader, _ = trainer.phase_loader(balanced, 2, "forward", None)
        assert loader.batch_size == 3, "each of four ranks loads a quarter of the global batch"


def run_main(*argv):
    """The trainer's main with data, backbone and loop stubbed; returns (records, printed, stop)."""
    records, printed = [], io.StringIO()

    def run_phase_stub(
        model,
        loader,
        checkpoint_dir,
        config=None,
        method=None,
        sampler=None,
        *,
        phase,
        class_order="forward",
        resume_ckpt=None,
        log=None,
        device=None,
    ):
        written = Path(config.checkpoint_path(checkpoint_dir))
        written.touch()
        records.append(
            {
                "phase": phase,
                "config": config,
                "method": method,
                "start": resume_ckpt,
                "wrote": written,
            }
        )
        return {"metrics": {}, "checkpoint": str(written)}

    stubs = {
        "run_phase": run_phase_stub,
        "build_audioclip": lambda *a, **k: None,
        "phase_loader": lambda *a, **k: (NoData(), None, None),
    }
    with patched(trainer, **stubs), contextlib.redirect_stdout(printed):
        try:
            trainer.main(list(argv))
        except SystemExit as stop:
            return records, printed.getvalue(), str(stop)
    return records, printed.getvalue(), None


def test_trainer_main():
    forward = ("--class-order", "forward")
    with repository_stand_in():
        _, _, stop = run_main("--method", "normal", *forward, "--phases", "1")
        assert stop and "--from-backbone to start from the backbone anyway" in stop, stop
        assert "--method bootstrap" in stop, stop
        # The stop names the way to read a bootstrap from another folder, and it says that the
        # bootstrap root moved only when --checkpoint-root moved it.
        assert "--set paths.bootstrap_root=<folder>" in stop, stop
        assert "follows --checkpoint-root" not in stop, stop
        _, _, moved = run_main(
            "--method", "normal", *forward, "--phases", "1", "--checkpoint-root", "other"
        )
        assert "found under other/bootstrap/forward" in moved, moved
        follows = "The bootstrap root follows --checkpoint-root unless ALPHAWISE_BOOTSTRAP is set"
        assert follows in moved, moved
        assert "--set paths.bootstrap_root=<folder>" in moved, moved
        _, _, set_apart = run_main(
            "--method",
            "normal",
            *forward,
            "--phases",
            "1",
            "--checkpoint-root",
            "other",
            "--set",
            "paths.bootstrap_root=boots",
        )
        assert "found under boots/forward" in set_apart, set_apart
        assert "follows --checkpoint-root" not in set_apart, set_apart
        # --checkpoint-root moves the bootstrap root with it, so the bootstrap is trained there.
        run_main("--method", "bootstrap", *forward, "--checkpoint-root", "elsewhere")
        records, printed, stop = run_main(
            "--method",
            "ewc",
            *forward,
            "--phases",
            "1,2",
            "--seed",
            "5",
            "--checkpoint-root",
            "elsewhere",
        )
        assert stop is None and [r["phase"] for r in records] == [1, 2]
        assert all(r["config"].seed == 5 and isinstance(r["method"], EWCMethod) for r in records)
        assert records[0]["wrote"].parts[:2] == ("elsewhere", "ewc_forward"), records[0]["wrote"]
        assert records[1]["start"] == str(records[0]["wrote"])
        assert printed.count("warning: 1 rank(s) load 192 triplets") == 1, printed
        # A later phase needs the one before it, with or without --from-backbone.
        raises(
            FileNotFoundError,
            lambda: run_main(
                "--method",
                "normal",
                *forward,
                "--phases",
                "3",
                "--from-backbone",
                "--checkpoint-root",
                "elsewhere",
            ),
            "phase 3 continues phase 2",
            "--start-checkpoint <path>",
        )


def test_start_checkpoint_that_is_not_a_file_stops():
    """A start that is named and missing must not leave the phase training from the weights
    the model happens to have, with the path printed as its start."""
    with tempfile.TemporaryDirectory() as scratch:
        typo = Path(scratch) / "typo.pth"
        raises(
            FileNotFoundError,
            lambda: quiet(
                lambda: run_phase(
                    ToyBackbone(),
                    toy_loader(1),
                    scratch,
                    phase=1,
                    resume_ckpt=str(typo),
                    device="cpu",
                )
            ),
            f"the start checkpoint of phase 1 is not there: {typo}",
        )
        assert not os.listdir(scratch), "nothing was trained and nothing was written"


def test_method_reads_at_the_next_phase_what_it_saved():
    """What a method returns from ``checkpoint_extras`` at one phase reaches it at the next
    through ``ctx.resume_blob``, and a phase without a start checkpoint has no blob."""

    class Carrying(ContinualMethod):
        def before_phase(self, ctx):
            self.found = ctx.resume_blob

        def checkpoint_extras(self, ctx):
            return {"carried": torch.full((2,), float(ctx.phase))}

    with tempfile.TemporaryDirectory() as scratch:
        found, start = [], None
        for phase in (1, 2):
            folder = Path(scratch) / f"phase_{phase}"
            folder.mkdir()
            method = Carrying()
            result = quiet(
                lambda: run_phase(
                    ToyBackbone(),
                    toy_loader(1),
                    folder,
                    config=LoopConfig(epochs=1),
                    method=method,
                    phase=phase,
                    resume_ckpt=start,
                    device="cpu",
                )
            )
            found.append(method.found)
            start = result["checkpoint"]
    assert found[0] is None
    assert found[1] and torch.equal(found[1]["carried"], torch.ones(2)), found[1]


if __name__ == "__main__":
    test_loop_on_a_toy_backbone()
    test_lwf_distillation_term()
    test_der_objective()
    test_cclip_adapters_and_consolidation()
    test_small_method_pieces()
    test_registry_builds_every_shipped_method()
    test_loop_settings_from_the_configuration()
    test_trainer_hands_its_settings_to_the_loader()
    test_trainer_main()
    test_start_checkpoint_that_is_not_a_file_stops()
    test_method_reads_at_the_next_phase_what_it_saved()
    print(
        "train OK: the loop on a toy backbone, a start checkpoint that is not a file, the extras "
        "of a method read back at the next phase, the terms of LwF, DER and C-CLIP, every shipped "
        "method built, the loop settings from the configuration, the settings handed to the "
        "loader, and the trainer's command line"
    )
