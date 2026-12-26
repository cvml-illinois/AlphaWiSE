"""The settings of the paper's runs as the shipped configs resolve them,
value by value: the training recipe, every method's hyperparameters, the coefficient fit, the
pairings, the objectives and the registry.

    python tests/paper/test_paper_settings.py      (or: python -m pytest tests)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alphawise.config import load  # noqa: E402
from alphawise.eval.runner import EvalSettings, registry_entry  # noqa: E402
from support import FIRST_LIST, SECOND_LIST, repository_stand_in  # noqa: E402

ADAMW = {
    "name": "adamw",
    "lr": 5.0e-5,
    "momentum": 0.9,
    "weight_decay": 0.01,
    "nesterov": True,
    "betas": [0.9, 0.999],
    "scale_group": {"enabled": True, "lr": 1.0e-6},
}
SGD = {
    "name": "sgd",
    "lr": 5.0e-5,
    "momentum": 0.9,
    "weight_decay": 5.0e-4,
    "nesterov": True,
    "betas": [0.9, 0.999],
    "scale_group": {"enabled": False, "lr": 1.0e-6},
}
PHASES = [1, 2, 3, 4, 5, 6, 7]


def test_training_recipe():
    base = load(env={})
    assert base["continual"] == {
        "num_phases": 8,
        "classes_per_phase": 79,
        "phase_classes": None,
        "class_order": "forward",
        "memory": {"size": 840, "balancing": True},
    }
    assert (base["train.epochs"], base["train.batch_size"], base["train.scheduler.gamma"]) == (
        30,
        192,
        0.96,
    )
    assert base["train.optimizer"] == SGD
    assert base["train.freeze"] == {"partial_training": False, "text_freeze": False}
    assert (base["eval.pool"], base["eval.min_eval_samples"]) == ("per_phase", 7000)
    assert base["data.train_clips"] == FIRST_LIST
    with repository_stand_in():
        assert EvalSettings.from_config(load(env={})).min_eval_samples == 7000


def test_method_hyperparameters():
    def method(name):
        return load(f"method/{name}.yaml", env={})

    for name in ("normal", "bootstrap", "lwf", "icarl", "cclip"):
        assert method(name)["train.optimizer"] == SGD, name
    for name in ("ewc", "der"):
        cfg = method(name)
        assert cfg["train.optimizer"] == ADAMW and cfg["train.ddp.static_graph"] is True, name
    assert method("bootstrap")["method.name"] == "normal"
    assert method("ewc")["method.ewc"] == {
        "scaling": 0.8,
        "fisher_batches": 64,
        "fisher_eps": 1.0e-3,
        "fisher_clamp_max": 1.0e4,
    }
    assert method("lwf")["method.lwf"] == {"temperature": 2.0, "distill_lambda": 0.1}
    assert method("icarl")["method.icarl"] == {
        "distillation": False,
        "distill_lambda": 1.0,
        "distill_start_phase": 2,
    }
    der = method("der")["method"]
    assert der["der"] == {
        "lambda_aux": 1.0,
        "lambda_sparse": 1.0e-5,
        "prune_ratio": 0.3,
        "pruned_filename": "model_weights_pruned.pth",
    }
    assert der["first_phase"] == {"method": "normal", "memory_size": 8400}
    assert method("cclip")["method.cclip"] == {
        "lora_rank": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.1,
        "merge_alpha": 0.5,
        "ckc_lambda": 1.0,
        "ckc_tau": 0.07,
        "projector_hidden": 512,
    }
    for name, balancing, clips in (
        ("normal", True, FIRST_LIST),
        ("ewc", True, FIRST_LIST),
        ("lwf", True, FIRST_LIST),
        ("icarl", False, SECOND_LIST),
        ("der", False, SECOND_LIST),
        ("cclip", False, SECOND_LIST),
    ):
        cfg = method(name)
        assert (cfg["continual.memory.balancing"], cfg["data.train_clips"]) == (balancing, clips), (
            name
        )
        assert cfg["train.freeze.partial_training"] is False, name


def test_coefficient_fit_and_pairings():
    fit = load("fusion/normal_ewc.yaml", env={})["fusion"]
    assert (fit["init_alpha"], fit["alpha"], fit["phases"], fit["expected_coefficients"]) == (
        0.5,
        None,
        PHASES,
        499,
    )
    assert fit["fit"] == {
        "directions": "joint",
        "epochs": 150,
        "batch_size": 64,
        "optimizer": {"lr": 1.0e-3},
        "loss_normalization": "legacy_audioclip",
        "audio_ttf_term": "legacy",
    }
    assert fit["data"] == {"memory_size": 840, "balance_current": True, "seed": 42}
    assert fit["output"] == {
        "model_filename": "learnable_wiseft_model.pth",
        "alphas_filename": "learned_alphas.pth",
    }
    assert fit["source"]["filename"] == "model_weights_epoch_30.pth"
    for stable in ("ewc", "lwf", "icarl"):
        source = load(f"fusion/normal_{stable}.yaml", env={})["fusion.source"]
        assert (source["un"]["method"], source["reg"]["method"]) == ("normal", stable)
        assert source["un"]["root"].endswith("/normal_forward") and source["reg"]["root"].endswith(
            f"/{stable}_forward"
        )
    half = load("fusion/wiseft_half.yaml", env={})
    assert (half["fusion.alpha"], half["fusion.fit.epochs"]) == (0.5, 0)
    for objective in ("a2t", "i2a", "i2t", "joint"):
        cfg = load("fusion/normal_ewc.yaml", f"fusion/objective_{objective}.yaml", env={})
        assert cfg["fusion.fit.directions"] == objective


def test_registry_names_each_run_by_its_key():
    cfg = load("checkpoints/registry_840.yaml", env={})
    assert (
        cfg["checkpoints.alphawise_filename"]
        == load("fusion/normal_ewc.yaml", env={})["fusion.output.model_filename"]
    )
    for order, entries in cfg["checkpoints.registry"].items():
        for key in entries:
            entry = registry_entry(cfg, key, order)
            if key == "bootstrap":
                assert (entry.root.parts[-2:], entry.filename, entry.phases) == (
                    ("bootstrap", order),
                    None,
                    (0,),
                )
                continue
            assert entry.root.name == f"{key}_{order}", (order, key, entry.root)
            assert entry.phases == tuple(PHASES), (order, key)
            trained = key in ("normal", "lwf", "ewc", "der", "icarl", "cclip")
            assert entry.filename == (None if trained else "learnable_wiseft_model.pth"), (
                order,
                key,
            )


if __name__ == "__main__":
    test_training_recipe()
    test_method_hyperparameters()
    test_coefficient_fit_and_pairings()
    test_registry_names_each_run_by_its_key()
    print(
        "paper settings OK: the training recipe, the hyperparameters of every method, the "
        "coefficient fit, the pairings and objectives, and the registry resolve to the values "
        "of the paper"
    )
