"""The settings of Table 5 as Appendix J of the paper states them,
and the statement of ``alphawise/continual_cls/config.py`` that the shipped image configs differ
from the defaults only in the benchmark and the output root, and that of
``alphawise/continual_audio/config.py`` that the shipped audio config differs from its defaults
in four keys.

    python tests/paper/test_class_incremental_settings.py      (or: python -m pytest tests)
"""

import contextlib
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import alphawise.continual_audio.__main__ as audio_main  # noqa: E402
import alphawise.continual_audio.config as audio_config  # noqa: E402
import alphawise.continual_cls.config as image_config  # noqa: E402
from alphawise.continual_audio.datasets import BENCHMARKS  # noqa: E402
from support import REPO  # noqa: E402


def test_appendix_j_settings():
    cifar = image_config.load_config(REPO / "configs/continual_cls_cifar100.yaml")
    imagenet_r = image_config.load_config(REPO / "configs/continual_cls_imagenet_r.yaml")
    for cfg, benchmark in ((cifar, "cifar100"), (imagenet_r, "imagenet_r")):
        assert cfg["benchmark"] == benchmark
        # "10 epochs per task", "10 tasks", "a class-balanced memory of 1,000 images ... a draw of
        # 500"
        assert (cfg["epochs"], cfg["num_tasks"], cfg["memory_size"], cfg["current_draw"]) == (
            10,
            10,
            1000,
            500,
        )
        assert cfg["backbone_checkpoint"] is None, "ViT-B/16 unless a run names another backbone"
        # Not in the paper's text: the shipped values of MagMax's recipe and of the fit.
        assert (cfg["optimizer"], cfg["lr"], cfg["weight_decay"], cfg["batch_size"]) == (
            "adamw",
            1.0e-5,
            0.1,
            128,
        )
        assert (cfg["ewc_lambda"], cfg["fisher_batches"], cfg["seed"]) == (1.0e6, 100, 42)
        assert (
            cfg["alpha_batch_size"],
            cfg["alpha_lr"],
            cfg["alpha_epochs"],
            cfg["init_alpha"],
        ) == (64, 1.0e-3, 50, 0.5)
        differing = {k for k in image_config.DEFAULTS if cfg[k] != image_config.DEFAULTS[k]}
        assert differing <= {"benchmark", "output_root"}, differing

    audio = audio_config.load_config(REPO / "configs/continual_audio_urbansound8k.yaml")
    # "five epochs per task", "500 clips and a draw of ... 200 clips", "five tasks of two classes"
    assert (audio["epochs"], audio["memory_size"], audio["current_draw"]) == (5, 500, 200)
    spec = BENCHMARKS["urbansound8k"]
    assert spec.classes_per_session == 2
    assert spec.train_folds == frozenset(range(1, 9)) and spec.test_folds == frozenset({9, 10})
    assert (audio["optimizer"], audio["lr"], audio["batch_size"], audio["amp"]) == (
        "adam",
        1.0e-5,
        32,
        False,
    )
    assert (audio["ewc_lambda"], audio["fisher_batches"], audio["seed"]) == (1000.0, 50, 42)
    assert (
        audio["alpha_batch_size"],
        audio["alpha_lr"],
        audio["alpha_epochs"],
        audio["init_alpha"],
    ) == (32, 1.0e-3, 50, 0.5)
    assert set(audio) == set(audio_config.DEFAULTS), "the shipped config states every key"
    # The audio defaults are not the paper's settings, and the module names the keys that differ.
    differing = {k for k in audio_config.DEFAULTS if audio[k] != audio_config.DEFAULTS[k]}
    assert differing == {"init_checkpoint", "epochs", "memory_size", "current_draw"}, differing
    assert all(f"``{key}``" in audio_config.__doc__ for key in differing), audio_config.__doc__
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed), contextlib.suppress(SystemExit):
        audio_main.main(["--help"])
    assert "configs/continual_audio_urbansound8k.yaml" in " ".join(printed.getvalue().split())


if __name__ == "__main__":
    test_appendix_j_settings()
    print(
        "class-incremental settings OK: the settings of Table 5 that Appendix J states, the other "
        "shipped values, the image configs equal to the built-in defaults but for the benchmark "
        "and the output root, and the four keys in which the audio config differs from its "
        "defaults"
    )
