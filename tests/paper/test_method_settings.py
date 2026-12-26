"""The method settings of the paper's runs, as the shipped configs resolve them.

EWC's four settings, iCaRL without distillation by default, DER's phase 1 as sequential
fine-tuning under the recipe of N on a memory of 8,400, the training data each method overlay
selects, and the warning at a per-rank batch other than the paper's 48.

    python tests/paper/test_method_settings.py      (or: python -m pytest tests)
"""

import contextlib
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import alphawise.train.__main__ as trainer  # noqa: E402
from alphawise.config import load  # noqa: E402
from alphawise.train.loop import LoopConfig  # noqa: E402
from alphawise.train.methods import DERMethod, ICaRLMethod, NormalMethod  # noqa: E402
from alphawise.train.methods.base import Batch, StepOutput  # noqa: E402
from support import (  # noqa: E402
    FIRST_LIST,
    SECOND_LIST,
    NoData,
    ToyBackbone,
    context,
    patched,
    repository_stand_in,
    toy_loader,
)


def test_ewc_settings():
    settings = load("method/ewc.yaml", env={})["method.ewc"]
    assert (
        settings["fisher_batches"],
        settings["scaling"],
        settings["fisher_eps"],
        settings["fisher_clamp_max"],
    ) == (64, 0.8, 1e-3, 1e4), settings


def test_icarl_distillation_is_off_by_default():
    settings = load("method/icarl.yaml", env={})["method.icarl"]
    assert settings["distillation"] is False, settings
    assert (settings["distill_lambda"], settings["distill_start_phase"]) == (1.0, 2), settings
    model = ToyBackbone()
    batch = Batch.collate(next(iter(toy_loader(1))), "cpu")
    (features, logits), loss = model(**batch.as_kwargs())
    out = StepOutput(features=features, logits=logits, loss=loss)
    for phase in range(1, 8):
        method = ICaRLMethod(**settings)
        method.before_phase(context(model, phase=phase))
        assert method.teacher is None and method.loss_terms(None, batch, out) == {}, phase


def train_records(*argv):
    """Run the trainer's main with stubbed data, backbone and loop; one record per phase."""
    records = []

    def phase_loader(cfg, phase, class_order, seed, emit_exemplar_flag=False):
        records.append(
            {
                "phase": phase,
                "memory": cfg["continual.memory.size"],
                "balancing": cfg["continual.memory.balancing"],
                "train_clips": cfg["data.train_clips"],
                "flag": emit_exemplar_flag,
            }
        )
        return NoData(), None, None

    def run_phase(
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
        method.before_phase(context(ToyBackbone(), phase=phase, checkpoint_dir=checkpoint_dir))
        written = Path(config.checkpoint_path(checkpoint_dir))
        written.touch()
        records[-1].update(config=config, method=method, start=resume_ckpt, wrote=written)
        return {"metrics": {}, "checkpoint": str(written)}

    stubs = {
        "run_phase": run_phase,
        "phase_loader": phase_loader,
        "build_audioclip": lambda *a, **k: None,
    }
    with patched(trainer, **stubs), contextlib.redirect_stdout(io.StringIO()):
        trainer.main(list(argv))
    return records


def test_der_first_phase_is_sequential_fine_tuning():
    with repository_stand_in():
        records = train_records(
            "--method",
            "der",
            "--class-order",
            "forward",
            "--from-backbone",
            "--set",
            "train.epochs=2",
            "--set",
            "method.der.lambda_aux=2.0",
        )
        normal = LoopConfig.from_config(
            load("method/normal.yaml", env={}, cli_overrides={"train.epochs": 2})
        )
        der = LoopConfig.from_config(
            load("method/der.yaml", env={}, cli_overrides={"train.epochs": 2})
        )
    assert [r["phase"] for r in records] == [1, 2, 3, 4, 5, 6, 7]
    first, later = records[0], records[1:]
    assert isinstance(first["method"], NormalMethod) and first["method"].modules() == {}
    assert getattr(first["method"], "teacher", None) is None, "no teacher at phase 1"
    assert first["config"] == normal and first["config"].optimizer == "sgd", first["config"]
    assert (first["memory"], first["balancing"], first["train_clips"]) == (8400, False, SECOND_LIST)
    assert first["wrote"].parent.parent.name == "der_forward", first["wrote"]
    for previous, record in zip(records, later):
        method = record["method"]
        assert isinstance(method, DERMethod) and method.lambda_aux == 2.0
        assert method.teacher is not None and set(method.modules()) == {"proj_head"}
        assert record["config"] == der and record["config"].optimizer == "adamw"
        assert (record["memory"], record["balancing"], record["train_clips"], record["flag"]) == (
            840,
            False,
            SECOND_LIST,
            True,
        ), record
        assert record["start"] == str(previous["wrote"]), "each phase starts from the last"


def test_training_data_of_each_method():
    """The bootstrap, N, EWC, LwF: the first clip list, class-balanced memory. iCaRL, DER,
    C-CLIP: the second list, not balanced. iCaRL and LwF train under the optimizer and
    schedule of N."""
    normal = load("method/normal.yaml", env={})
    for method, balancing, clips in (
        ("bootstrap", True, FIRST_LIST),
        ("normal", True, FIRST_LIST),
        ("ewc", True, FIRST_LIST),
        ("lwf", True, FIRST_LIST),
        ("icarl", False, SECOND_LIST),
        ("der", False, SECOND_LIST),
        ("cclip", False, SECOND_LIST),
    ):
        cfg = load(f"method/{method}.yaml", env={})
        assert (cfg["continual.memory.balancing"], cfg["data.train_clips"]) == (balancing, clips), (
            method
        )
        assert cfg["continual.memory.size"] == 840, method
    for method in ("icarl", "lwf", "bootstrap"):
        assert LoopConfig.from_config(
            load(f"method/{method}.yaml", env={})
        ) == LoopConfig.from_config(normal), method


def test_rank_batch_warning():
    """Silent at the paper's four ranks of 48, a warning otherwise, the smoke's batch included."""
    assert trainer.rank_batch_warning(192, 4) is None
    warning = trainer.rank_batch_warning(192, 1)
    assert warning is not None and "192" in warning and "four ranks of 48" in warning, warning
    assert "without gradient accumulation" in warning, warning
    smoke = load("experiments/paper/artifacts/smoke.yaml", "method/normal.yaml", env={})
    assert trainer.rank_batch_warning(smoke["train.batch_size"], 1) is not None, "smoke: 4, 1 rank"


if __name__ == "__main__":
    test_ewc_settings()
    test_icarl_distillation_is_off_by_default()
    test_der_first_phase_is_sequential_fine_tuning()
    test_training_data_of_each_method()
    test_rank_batch_warning()
    print(
        "method settings OK: EWC at 64 / 0.8 / 1e-3 / 1e4, iCaRL distills only when asked, "
        "DER phase 1 trains as N on a memory of 8,400, each overlay selects its training data, "
        "a per-rank batch other than 48 warns"
    )
