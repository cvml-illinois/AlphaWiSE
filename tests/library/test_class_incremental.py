"""The class-incremental benchmarks of Table 5: the flat configuration, the task split, the
fitting set, the results table, EWC, the merges, and the image benchmark end to end on its own
tiny CLIP and generated corpus (CPU, seconds). The audio benchmark is covered as far as it runs
without the AudioCLIP backbone.

    python tests/library/test_class_incremental.py      (or: python -m pytest tests)
"""

import csv
import json
import pickle
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import alphawise.continual_audio.__main__ as audio_main  # noqa: E402
import alphawise.continual_audio.train as audio_train  # noqa: E402
import alphawise.continual_cls.__main__ as image_main  # noqa: E402
import alphawise.continual_cls.fuse as image_fuse  # noqa: E402
import alphawise.continual_cls.train as image_train  # noqa: E402
from alphawise.continual_audio.datasets import SessionPlan, prompt_of  # noqa: E402
from alphawise.continual_audio.datasets import balanced_draw as audio_draw  # noqa: E402
import alphawise.continual_audio.fuse as audio_fuse  # noqa: E402
from alphawise.analysis.coefficients import read_alphas  # noqa: E402
from alphawise.continual_audio.fuse import fit_task, magmax_merge as audio_magmax, merge_tasks  # noqa: E402
from alphawise.continual_clip.datasets import CLIP_MEAN, CLIP_STD, image_transforms  # noqa: E402
from alphawise.continual_clip.config import load_flat_config, parse_methods, parse_overrides  # noqa: E402
from alphawise.continual_clip.ewc import EWC  # noqa: E402
from alphawise.continual_clip.memory import balanced_quota  # noqa: E402
from alphawise.continual_clip.model import branch_of, build_clip, tokenize  # noqa: E402
from alphawise.continual_clip.optimize_alpha import fixed_blend  # noqa: E402
from alphawise.continual_clip.stages import SMOKE_MARK  # noqa: E402
from alphawise.continual_clip.synthetic import make_tiny_clip_checkpoint  # noqa: E402
from alphawise.continual_cls.datasets import (  # noqa: E402
    ImageSet,
    Split,
    load_benchmark,
    seen_classes,
    task_classes,
)
from alphawise.continual_cls.memory import balanced_draw, fitting_set  # noqa: E402
from alphawise.continual_cls.metrics import (  # noqa: E402
    METHODS,
    read_results,
    seen_accuracy,
    summary_table,
    write_results,
)
from alphawise.continual_cls.model import ZeroShotClassifier, prompt  # noqa: E402
from alphawise.utils.checks import FileNotFoundStop, KeyStop, ValueStop  # noqa: E402
from alphawise.utils.paths import assets_dir  # noqa: E402
from alphawise.utils.simple_tokenizer import BPE_VOCAB  # noqa: E402
from support import (  # noqa: E402
    quiet,
    raises,
    repository_stand_in,
    same,
    toy_tokenizer,
    urbansound_like,
    weights,
)


def test_flat_configuration():
    defaults = {"lr": 1.0e-5, "epochs": 10, "root": "data"}
    with repository_stand_in() as scratch:
        (scratch / "a.yaml").write_text("epochs: 3\nroot: from_file\n")
        cfg = load_flat_config(defaults, scratch / "a.yaml", overrides={"root": "from_set"})
        assert cfg == {"lr": 1.0e-5, "epochs": 3, "root": "from_set"}, "defaults < file < --set"
        assert defaults["epochs"] == 10, "the defaults are not edited"
        (scratch / "typo.yaml").write_text("epoch: 3\n")
        raises(
            KeyStop,
            lambda: load_flat_config(defaults, scratch / "typo.yaml"),
            "typo.yaml",
            "unknown keys",
            "epoch",
            "The keys are epochs, lr, root. Use one of them",
        )
        raises(
            KeyStop,
            lambda: load_flat_config(defaults, overrides={"lrr": 1}),
            "--set",
            "unknown keys",
            "lrr",
            "The keys are epochs, lr, root",
        )
        message = raises(
            FileNotFoundStop,
            lambda: load_flat_config(defaults, scratch / "nosuch.yaml"),
            "the config file is not there",
            "nosuch.yaml",
            "Give the path of a config file that exists",
        )
        assert message.endswith(
            "A relative path is read from the directory that the command runs in."
        )
    parsed = parse_overrides(["lr=1.0e-3", "epochs=4", "root=x/y", "amp=false", "ckpt=null"])
    assert parsed == {"lr": 1.0e-3, "epochs": 4, "root": "x/y", "amp": False, "ckpt": None}
    raises(ValueStop, lambda: parse_overrides(["epochs"]), "expected key=value, got 'epochs'")
    assert parse_methods("ft,ewc", METHODS) == ["ft", "ewc"]
    raises(
        ValueStop,
        lambda: parse_methods("ft,sgd", METHODS),
        "unknown methods ['sgd']; choose from ['ft', 'ewc', 'wiseft', 'magmax', 'alphawise']",
    )


def test_task_split_and_fitting_set():
    assert balanced_quota(10, 3) == [4, 3, 3] and balanced_quota(2, 4) == [1, 1, 0, 0]
    tasks = task_classes(6, 3, 42)
    assert sorted(c for task in tasks for c in task) == list(range(6)) and {
        len(t) for t in tasks
    } == {2}
    assert tasks == task_classes(6, 3, 42), "the split is a function of the seed"
    assert tasks != [[0, 1], [2, 3], [4, 5]], "the classes are permuted, not taken in index order"
    assert any(task_classes(20, 4, 42) != task_classes(20, 4, seed) for seed in (1, 2, 3))
    raises(
        ValueStop,
        lambda: task_classes(7, 3, 42),
        "7 classes",
        "3 equal tasks",
        "--set num_tasks=<divisor>",
    )
    assert seen_classes(tasks, 2) == tasks[0] + tasks[1], "head order is task order"
    assert seen_classes(tasks, 0) == []

    labels = np.repeat(np.arange(6), 10)  # ten training images per class, index = 10 * class + k
    split = Split(list(range(60)), labels)
    draw = balanced_draw(split, [0, 3], 8, seed=42)
    assert len(draw) == 8 and sorted(set(int(labels[i]) for i in draw)) == [0, 3]
    assert [int(labels[i]) for i in draw].count(0) == 4, (
        "the budget is spread evenly over the classes"
    )
    assert draw != sorted(draw), "each class contributes a seeded permutation, not its first images"
    assert (
        draw == balanced_draw(split, [0, 3], 8, seed=42) != balanced_draw(split, [0, 3], 8, seed=7)
    )
    smaller = balanced_draw(split, [0, 3], 4, seed=42)
    assert set(smaller) < set(draw), "a smaller budget drops exemplars instead of resampling"

    cfg = {"memory_size": 6, "current_draw": 4, "seed": 42}
    first = fitting_set(split, tasks, 1, cfg)
    assert first["memory"] == [] and len(first["current"]) == 4
    assert {int(labels[i]) for i in first["current"]} == set(tasks[0])
    third = fitting_set(split, tasks, 3, cfg)
    assert {int(labels[i]) for i in third["memory"]} == set(tasks[0] + tasks[1]), (
        "memory: earlier tasks only"
    )
    assert len(third["memory"]) == 6 and len(third["current"]) == 4
    assert {int(labels[i]) for i in third["current"]} == set(tasks[2]), (
        "current draw: this task only"
    )


def test_corpora_and_preprocessing():
    from PIL import Image

    with repository_stand_in() as scratch:
        # ImageNet-R layout: class folders plus a class list whose line order must not matter.
        root = scratch / "data/imagenet-r"
        wnids = ["n03", "n01", "n02"]
        for wnid in wnids:
            (root / "imagenet-r" / wnid).mkdir(parents=True)
            for k in range(10):
                Image.new("RGB", (8, 8), (k, k, k)).save(root / "imagenet-r" / wnid / f"{k}.jpg")
        (root / "wnid_to_name.txt").write_text("".join(f"{w}\tname of {w}\n" for w in wnids))
        cfg = {"benchmark": "imagenet_r", "data_root": str(scratch / "data"), "seed": 42}
        bench = load_benchmark(cfg)
        assert bench.classes == ("name of n01", "name of n02", "name of n03"), (
            "labels are in wnid order"
        )
        assert len(bench.train.images) == 24 and len(bench.test.images) == 6, "the 80/20 split"
        assert not set(bench.train.images) & set(bench.test.images)
        assert all(
            f"/n0{label + 1}/" in path
            for path, label in zip(bench.train.images, bench.train.labels)
        )
        assert (
            len(set(bench.test.labels.tolist())) > 1
            or len(set(bench.train.labels[:10].tolist())) > 1
        ), "the corpus is shuffled before the cut"
        assert bench.train.images == load_benchmark(cfg).train.images, (
            "the split is a function of the seed"
        )
        assert bench.train.images != load_benchmark({**cfg, "seed": 7}).train.images
        raises(
            ValueStop,
            lambda: load_benchmark({**cfg, "benchmark": "mine"}),
            "benchmark is 'mine'",
            "It must be one of cifar100, imagenet_r",
            "--set benchmark=cifar100",
        )
        nowhere = {**cfg, "data_root": str(scratch / "nowhere")}
        raises(
            FileNotFoundStop,
            lambda: load_benchmark(nowhere),
            "ImageNet-R not found",
            "wnid_to_name.txt",
            "--set data_root=<folder that holds imagenet-r/>",
        )
        raises(
            FileNotFoundStop,
            lambda: load_benchmark({**nowhere, "benchmark": "cifar100"}),
            "CIFAR-100 not found",
            "cifar-100-python.tar.gz",
            "--set data_root=<folder that holds cifar100/>",
        )
        other = scratch / "other" / "imagenet-r"
        (other / "imagenet-r" / "n01").mkdir(parents=True)
        (other / "wnid_to_name.txt").write_text("n01 name of n01\n")
        elsewhere = {**cfg, "data_root": str(scratch / "other")}
        raises(
            ValueStop,
            lambda: load_benchmark(elsewhere),
            "expected 'wnid<TAB>class name'",
            "as its wnid, a tab and its name",
        )
        (other / "wnid_to_name.txt").write_text("n01\tname of n01\n")
        raises(
            FileNotFoundStop,
            lambda: load_benchmark(elsewhere),
            "no images found under",
            "n01",
            "--set data_root=<folder that holds imagenet-r/>",
        )
        (other / "wnid_to_name.txt").write_text("n02\tname of n02\n")  # n02 has no folder
        raises(FileNotFoundStop, lambda: load_benchmark(elsewhere), "no images found under", "n02")

        # CIFAR-100: the official pickles, read without torchvision.
        folder = scratch / "data/cifar100/cifar-100-python"
        folder.mkdir(parents=True)
        pixels = np.arange(2 * 3072, dtype=np.uint8).reshape(2, 3072)
        for name, labels in (("train", [1, 0]), ("test", [0, 1])):
            with open(folder / name, "wb") as handle:
                pickle.dump({b"data": pixels, b"fine_labels": labels}, handle)
        with open(folder / "meta", "wb") as handle:
            pickle.dump({b"fine_label_names": [b"apple", b"aquarium_fish"]}, handle)
        (folder / "test").rename(folder / "elsewhere")
        raises(
            FileNotFoundStop,
            lambda: load_benchmark({**cfg, "benchmark": "cifar100"}),
            "expected the python pickles train, test and meta under",
        )
        (folder / "elsewhere").rename(folder / "test")
        cifar = load_benchmark({**cfg, "benchmark": "cifar100"})
        assert cifar.classes == ("apple", "aquarium fish") and cifar.train.labels.tolist() == [1, 0]
        assert cifar.train.images.shape == (2, 32, 32, 3)
        assert cifar.train.images[0, 0, 1].tolist() == [1, 1025 % 256, 2049 % 256], (
            "CHW bytes become HWC pixels"
        )

        subset = ImageSet(cifar.train, [0, 1], [1, 0], train=False, resolution=32)
        assert [subset[i][1] for i in range(2)] == [0, 1], (
            "the target is the position of the class in the head"
        )
        assert tuple(subset[0][0].shape) == (3, 32, 32)

    assert CLIP_MEAN == (0.48145466, 0.4578275, 0.40821073) and CLIP_STD == (
        0.26862954,
        0.26130258,
        0.27577711,
    ), "the normalization OpenAI publishes for CLIP"
    flat = Image.new("RGB", (64, 64), (128, 64, 255))
    tensor = image_transforms(train=False, resolution=32)(flat)
    expected = [(v / 255 - m) / s for v, m, s in zip((128, 64, 255), CLIP_MEAN, CLIP_STD)]
    assert torch.allclose(tensor[:, 0, 0], torch.tensor(expected), atol=1e-4), (
        "CLIP's published normalization"
    )
    ramp = Image.fromarray(np.tile(np.arange(256, dtype=np.uint8)[None, :, None], (32, 1, 3)))
    torch.manual_seed(0)
    first = image_transforms(train=False, resolution=32)(ramp)
    torch.manual_seed(1)
    assert torch.equal(first, image_transforms(train=False, resolution=32)(ramp)), (
        "evaluation is deterministic"
    )
    center = (first[0, 0, 15] * CLIP_STD[0] + CLIP_MEAN[0]) * 255
    assert 120 < float(center) < 136, "the evaluation crop is the center crop"


def test_files_the_image_reader_leaves_out_are_counted():
    """The ImageNet-R reader takes .jpg and .jpeg. One line counts the other files of the class
    folders, the split of the images stays the same, and nothing is printed when the folders
    hold no other file."""
    from PIL import Image

    with repository_stand_in() as scratch:
        folder = scratch / "data/imagenet-r/imagenet-r"
        for wnid in ("n01", "n02"):
            (folder / wnid).mkdir(parents=True)
            for name in ("a.jpg", "b.jpeg", "c.JPG"):
                Image.new("RGB", (8, 8)).save(folder / wnid / name, format="JPEG")
        (folder.parent / "wnid_to_name.txt").write_text("n01\tone\nn02\ttwo\n")
        cfg = {"benchmark": "imagenet_r", "data_root": str(scratch / "data"), "seed": 42}
        complete, printed = quiet(load_benchmark, cfg)
        assert printed == "" and len(complete.train.images) + len(complete.test.images) == 6
        Image.new("RGB", (8, 8)).save(folder / "n02" / "aa.png")
        mixed, printed = quiet(load_benchmark, cfg)
        assert printed.count("\n") == 1 and "skipped 1 files" in printed, printed
        assert "n02/aa.png" in printed, printed
        assert mixed.train.images == complete.train.images
        assert mixed.test.images == complete.test.images


def test_results_table():
    rows = [
        {"method": "ewc", "train_task": 1, "eval_task": 1, "n_test": 10, "acc": 0.5},
        {"method": "ft", "train_task": 1, "eval_task": 1, "n_test": 10, "acc": 0.9},
        {"method": "ft", "train_task": 2, "eval_task": 1, "n_test": 10, "acc": 0.1},
        {"method": "ft", "train_task": 2, "eval_task": 2, "n_test": 30, "acc": 0.9},
    ]
    with repository_stand_in() as scratch:
        raises(
            FileNotFoundStop,
            lambda: read_results(scratch / "nothing_here" / "results.csv"),
            "the results file is not there",
            "nothing_here",
            "Run the evaluate stage first",
            "--set output_root=<folder>",
        )
        write_results(rows, scratch / "r.csv")
        stored = read_results(scratch / "r.csv")
        assert [r["method"] for r in stored] == ["ft", "ft", "ft", "ewc"], (
            "methods in the table's order"
        )
        again = [
            {"method": "ft", "train_task": 2, "eval_task": 1, "n_test": 10, "acc": 0.3},
            {"method": "ft", "train_task": 2, "eval_task": 2, "n_test": 30, "acc": 0.5},
        ]
        write_results(again, scratch / "r.csv")
        stored = read_results(scratch / "r.csv")
        assert len(stored) == 4, "a re-evaluated (method, train_task) replaces its rows"
        assert [r["acc"] for r in stored if r["method"] == "ft"] == [
            "0.900000",
            "0.300000",
            "0.500000",
        ]
        assert [r["acc"] for r in stored if r["method"] == "ewc"] == ["0.500000"], (
            "other rows are kept"
        )
    seen = seen_accuracy(rows)
    assert abs(seen[("ft", 2)] - (0.1 * 10 + 0.9 * 30) / 40) < 1e-12, (
        "n_test-weighted, not the mean of the rows"
    )
    table = summary_table(rows, 2).splitlines()
    # last = after task 2, avg = (0.9 + 0.7) / 2
    assert table[2] == "| ft | 0.7000 | 0.8000 |", table
    assert table[3] == "| ewc | nan | nan |", "a method without the last task shows nan"


class Probe(nn.Module):
    """A two-parameter model with the forward the EWC of the image benchmark calls."""

    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.tensor([1.0, -2.0]))
        self.frozen = nn.Parameter(torch.tensor([5.0]), requires_grad=False)

    def forward(self, image, target):
        return (self.w * image).sum() + 0.0 * target.sum()


def test_image_ewc():
    model, device = Probe(), torch.device("cpu")
    ewc = EWC(scaling=10.0, fisher_batches=2, fisher_eps=0.0)
    assert float(ewc.penalty(model, device)) == 0.0, "no penalty before the first snapshot"
    batches = [
        (torch.tensor([1.0, 2.0]), torch.zeros(1)),
        (torch.tensor([3.0, 0.0]), torch.zeros(1)),
        (torch.tensor([100.0, 100.0]), torch.zeros(1)),
    ]
    ewc.estimate_and_snapshot(model, batches, device, lambda batch, device: batch)
    fisher = ewc.snapshots[0]["fisher"]
    assert set(fisher) == {"w"}, "only trainable parameters are protected"
    assert torch.allclose(fisher["w"], torch.tensor([(1.0 + 9.0) / 2, (4.0 + 0.0) / 2])), (
        "the mean squared gradient over fisher_batches batches"
    )
    assert ewc.penalty(model, device).item() == 0.0, "zero at the anchor"
    with torch.no_grad():
        model.w.add_(torch.tensor([1.0, 2.0]))
    assert abs(ewc.penalty(model, device).item() - 10.0 * (5.0 * 1.0 + 2.0 * 4.0)) < 1e-5, (
        "scaling * sum F (theta - anchor)^2, and the anchor is a copy"
    )
    ewc.estimate_and_snapshot(model, batches[:1], device, lambda batch, device: batch)
    assert len(ewc.snapshots) == 2, "snapshots accumulate over tasks"
    restored = EWC(scaling=10.0)
    restored.load_state_dict(ewc.state_dict())
    assert restored.penalty(model, device).item() == ewc.penalty(model, device).item()
    latest = EWC(scaling=10.0, accumulate=False)
    latest.estimate_and_snapshot(model, batches, device, lambda batch, device: batch)
    latest.estimate_and_snapshot(model, batches, device, lambda batch, device: batch)
    assert len(latest.snapshots) == 1


def vocabulary_missing() -> bool:
    return not (assets_dir() / BPE_VOCAB).exists()


def test_tokenizer_truncates_long_text():
    if vocabulary_missing():
        try:
            import pytest
        except ImportError:
            return
        pytest.skip(f"the vocabulary {BPE_VOCAB} is not under {assets_dir()}")
    long = tokenize("word " * 200)
    assert long.shape == (1, 77) and int(long[0].max()) == 49407 and int(long[0, 76]) == 49407, (
        "over-long text is truncated and keeps its end-of-text token"
    )


@toy_tokenizer
def test_clip_helpers_and_merges():
    with repository_stand_in() as scratch:
        base = make_tiny_clip_checkpoint(scratch / "base.pt", resolution=32)
        clip = build_clip(base)
        stored = torch.load(base, weights_only=True)
        assert all(torch.equal(clip.state_dict()[k], v) for k, v in stored.items()), (
            "a checkpoint round-trips exactly through build_clip (no fp16 rounding)"
        )
        assert branch_of("visual.proj") == "image" and branch_of("logit_scale") == "temperature"
        assert branch_of("transformer.resblocks.0.attn.in_proj_weight") == "text"

        head = ZeroShotClassifier(
            clip, [prompt("goldfish"), prompt("stingray"), prompt("goldfish")]
        )
        assert prompt("goldfish") == "a photo of a goldfish."
        assert torch.allclose(head.head.norm(dim=-1), torch.ones(3), atol=1e-5)
        assert torch.equal(head.head[0], head.head[2]), "the head row is a function of the prompt"
        head.freeze_text_tower()
        trainable = {name.split(".")[0] for name, p in clip.named_parameters() if p.requires_grad}
        assert trainable == {"visual"}, "only the image encoder trains"
        image = torch.randn(2, 3, 32, 32)
        logits = head.logits(image)
        features = clip.encode_image(image)
        cosine = nn.functional.normalize(features, dim=-1) @ head.head.t()
        assert torch.allclose(logits, clip.logit_scale.exp() * cosine, atol=1e-4), (
            "scaled cosine similarity"
        )
        assert torch.allclose(
            head(image, torch.tensor([0, 1])),
            nn.functional.cross_entropy(logits, torch.tensor([0, 1])),
        )

        un, reg = dict(stored), dict(stored)
        un["visual.proj"] = stored["visual.proj"] + 2.0
        reg["visual.proj"] = stored["visual.proj"].clone()
        reg["visual.proj"][0] -= 3.0
        for name, state in (("un", un), ("reg", reg)):
            torch.save({"model_state_dict": state}, scratch / f"{name}.pt")
        cfg = {"backbone_checkpoint": str(base)}
        merged, _ = quiet(
            image_fuse.magmax_merge,
            cfg,
            str(scratch / "un.pt"),
            str(scratch / "reg.pt"),
            scratch / "magmax",
        )
        merged = weights(merged)
        shift = merged["visual.proj"] - stored["visual.proj"]
        assert torch.allclose(shift[0], torch.full_like(shift[0], -3.0)), (
            "the larger-magnitude task vector wins"
        )
        assert torch.allclose(shift[1:], torch.full_like(shift[1:], 2.0))
        assert torch.equal(merged["token_embedding.weight"], stored["token_embedding.weight"])

        for alpha, expect in ((1.0, un), (0.0, reg)):
            out, _ = quiet(
                fixed_blend,
                str(scratch / "un.pt"),
                str(scratch / "reg.pt"),
                alpha,
                str(scratch / f"blend_{alpha}"),
                cfg,
                "cpu",
            )
            assert torch.allclose(weights(out)["visual.proj"], expect["visual.proj"], atol=1e-6), (
                alpha
            )
        out, _ = quiet(
            fixed_blend,
            str(scratch / "un.pt"),
            str(scratch / "reg.pt"),
            0.25,
            str(scratch / "blend_q"),
            cfg,
            "cpu",
        )
        assert torch.allclose(
            weights(out)["visual.proj"],
            0.25 * un["visual.proj"] + 0.75 * reg["visual.proj"],
            atol=1e-5,
        ), "alpha weights the plastic endpoint"
        alphas = np.load(scratch / "blend_q/alpha.npy")
        assert len(alphas) == len(list(clip.named_parameters())) and np.allclose(alphas, 0.25)
        learned = torch.load(scratch / "blend_q/learned_alphas.pth", weights_only=True)
        assert {"beta", "alphas", "report", "endpoints", "kind"} <= set(learned)
        assert learned["report"]["all"]["count"] == len(alphas)
        assert learned["report"]["image"]["count"] + learned["report"]["text"]["count"] + 1 == len(
            alphas
        )

    un = {"w": torch.tensor([3.0, 0.5]), "steps": torch.tensor(7)}
    reg = {"w": torch.tensor([1.0, 2.0]), "steps": torch.tensor(9)}
    merged = audio_magmax({"w": torch.tensor([1.0, 1.0]), "steps": torch.tensor(0)}, un, reg)
    assert merged["w"].tolist() == [3.0, 2.0] and int(merged["steps"]) == 9


@toy_tokenizer
def test_image_benchmark_end_to_end():
    with repository_stand_in() as scratch:
        base = ["--set", "data_root=data", "--set", "output_root=out"]
        quiet(image_main.main, [*base, "smoke"])
        out = scratch / "out"
        order = json.loads((out / "class_order.json").read_text())
        assert sorted(order["class_order"]) == [0, 1, 2, 3] and [
            len(t) for t in order["tasks"]
        ] == [2, 2]
        tiny = weights(out / "tiny_clip.pt")
        stage = {
            m: {t: weights(out / m / f"task_{t}/model_weights.pth") for t in (1, 2)}
            for m in METHODS
        }
        text_names = [k for k in tiny if branch_of(k) != "image"]
        for method in METHODS:
            for task in (1, 2):
                assert all(torch.equal(stage[method][task][k], tiny[k]) for k in text_names), (
                    f"{method} task {task}: the text tower and the temperature stay pretrained"
                )
        moved = [k for k in tiny if not torch.equal(stage["ft"][1][k], tiny[k])]
        assert moved and all(k.startswith("visual.") for k in moved), (
            "training moves the image encoder only"
        )
        assert same(stage["ft"][1], stage["ewc"][1]), (
            "task 1 has no penalty, so ft and ewc coincide"
        )
        assert not same(stage["ft"][2], stage["ewc"][2]), (
            "from task 2 on the penalty separates them"
        )
        assert not same(stage["ft"][2], stage["ft"][1]), "task 2 continues from task 1 and moves on"
        tasks = task_classes(4, 2, 42)
        record = torch.load(out / "ft/task_2/model_weights.pth", weights_only=True)
        assert record["classes"] == tasks[1] and record["task"] == 2 and record["method"] == "ft"
        learned = torch.load(out / "alphawise/task_2/learned_alphas.pth", weights_only=True)[
            "alphas"
        ]
        assert all(v == 0.5 for k, v in learned.items() if branch_of(k) != "image"), (
            "tensors equal in both endpoints keep their initial coefficient"
        )
        assert sum(v != 0.5 for k, v in learned.items() if branch_of(k) == "image") > 10, (
            "the fit moves coefficients"
        )
        name = "visual.proj"
        assert torch.allclose(
            stage["wiseft"][2][name],
            0.5 * (stage["ft"][2][name] + stage["ewc"][2][name]),
            atol=1e-6,
        ), "the fixed blend is the midpoint"
        d_un, d_reg = stage["ft"][2][name] - tiny[name], stage["ewc"][2][name] - tiny[name]
        assert torch.allclose(
            stage["magmax"][2][name],
            tiny[name] + torch.where(d_un.abs() >= d_reg.abs(), d_un, d_reg),
            atol=1e-6,
        ), "MagMax keeps the larger-magnitude task vector, from the backbone"

        with open(out / "results.csv", newline="") as handle:
            rows = list(csv.DictReader(handle))
        bench = load_benchmark({"benchmark": "imagenet_r", "data_root": "data", "seed": 42})
        per_task = [len(bench.test.indices_of(task)) for task in tasks]
        assert [
            int(r["n_test"]) for r in rows if r["method"] == "ft" and r["train_task"] == "2"
        ] == per_task, "row k scores the test images of task k"
        assert len(rows) == 5 * 3 and {r["method"] for r in rows} == set(METHODS)
        assert all(
            sum(int(r["n_test"]) for r in rows if r["method"] == m and r["train_task"] == "2") == 24
            for m in METHODS
        ), "after the last task every test image is scored once"
        assert (out / "summary.md").read_text().splitlines()[2].startswith("| ft |")
        fit_2 = json.loads((out / "alphawise/task_2/fitting_set.json").read_text())
        assert json.loads((out / "alphawise/task_1/fitting_set.json").read_text())["memory"] == []
        assert len(fit_2["memory"]) == 8 and len(fit_2["current"]) == 8

        # The fit reads training images only, of the classes seen so far, and alpha weights ft.
        captured = {}
        real_fit = image_main.fit_alpha

        def spy(cfg, endpoint_un, endpoint_reg, dataset, prompts, out_dir, device, **task):
            captured.update(un=endpoint_un, reg=endpoint_reg, dataset=dataset, prompts=prompts)
            return real_fit(
                cfg, endpoint_un, endpoint_reg, dataset, prompts, out_dir, device, **task
            )

        # A stage of a run of one's own does not write into a folder of the smoke, so the
        # stages below work on a copy of its results without its mark.
        run = scratch / "run"
        shutil.copytree(out, run, ignore=shutil.ignore_patterns(SMOKE_MARK))
        smoke = [
            arg for k, v in image_main.SMOKE_OVERRIDES.items() for arg in ("--set", f"{k}={v}")
        ]
        stages = [
            *smoke,
            "--set",
            "data_root=data",
            "--set",
            f"output_root={run}",
            "--set",
            f"backbone_checkpoint={out / 'tiny_clip.pt'}",
        ]
        image_main.fit_alpha = spy
        try:
            quiet(
                image_main.main,
                [
                    *stages,
                    "--set",
                    "init_alpha=0.999",
                    "--set",
                    "alpha_epochs=0",
                    "fit",
                    "--tasks",
                    "2",
                    "--overwrite",
                ],
            )
        finally:
            image_main.fit_alpha = real_fit
        assert "/ft/" in captured["un"] and "/ewc/" in captured["reg"], (
            "alpha weights the ft endpoint"
        )
        dataset = captured["dataset"]
        labels = dataset.split.labels
        assert len(labels) == 96, (
            "the fit reads the training split (96 of the 120 generated images)"
        )
        assert [int(labels[i]) for i in fit_2["memory"]] and {
            int(labels[i]) for i in fit_2["memory"]
        } == set(tasks[0]), "the memory holds earlier classes only"
        assert captured["prompts"] == [
            prompt(order_name) for task in order["tasks"] for order_name in task
        ]
        near_ft = weights(run / "alphawise/task_2/model_weights.pth")[name]
        assert torch.allclose(
            near_ft, 0.999 * stage["ft"][2][name] + 0.001 * stage["ewc"][2][name], atol=1e-6
        )

        # A trajectory continued in a new process is the trajectory of the unbroken run.
        for method in ("ft", "ewc"):
            resumed = scratch / f"resumed_{method}"
            shutil.copytree(out / method / "task_1", resumed / method / "task_1")
            started, real_build = [], image_train.build_clip
            image_train.build_clip = lambda checkpoint=None: (
                started.append(checkpoint) or real_build(checkpoint)
            )
            try:
                quiet(
                    image_main.main,
                    [
                        *stages,
                        "--set",
                        f"output_root={resumed}",
                        "train",
                        "--method",
                        method,
                        "--tasks",
                        "2",
                    ],
                )
            finally:
                image_train.build_clip = real_build
            assert started == [str(resumed / method / "task_1/model_weights.pth")], (
                "task 2 starts from the same method's task-1 checkpoint"
            )
            assert same(weights(resumed / method / "task_2/model_weights.pth"), stage[method][2]), (
                f"{method}: task 2 resumed from task 1 equals task 2 of the unbroken run"
            )
        state = torch.load(out / "ewc/task_2/ewc_state.pth", weights_only=True)
        assert len(state["snapshots"]) == 2 and state["scaling"] == 100.0

        # Evaluation after task t ranks over the classes of tasks 1..t and no later one.
        _, printed = quiet(
            image_main.main, [*stages, "evaluate", "--methods", "ft", "--tasks", "1", "--overwrite"]
        )
        assert "over 2 seen classes" in printed, (
            "after task 1 the head holds the classes of task 1 only"
        )
        after = read_results(run / "results.csv")
        assert len(after) == 15, "re-evaluating one (method, task) replaces its row"
        first = [r for r in after if r["method"] == "ft" and r["train_task"] == "1"]
        assert len(first) == 1 and first[0]["eval_task"] == "1" and int(first[0]["n_test"]) < 24


def test_audio_session_plan_and_merges():
    classes = ["air_conditioner", "car_horn", "dog_bark", "drilling", "siren", "street_music"]
    with repository_stand_in() as scratch:
        plan = SessionPlan("urbansound8k", urbansound_like(scratch / "data", classes), 42)
        raises(
            ValueStop,
            lambda: SessionPlan("mine", scratch / "data", 42),
            "benchmark is 'mine'",
            "It must be one of urbansound8k, smoke",
            "--set benchmark=urbansound8k",
        )
        raises(
            FileNotFoundStop,
            lambda: SessionPlan("urbansound8k", scratch / "nowhere", 42),
            "UrbanSound8K not found",
            "UrbanSound8K.csv",
            "UrbanSound8K.tar.gz",
            "--set data_root=<folder that holds urbansound8k/>",
        )
        assert plan.num_sessions == 3 and all(len(s) == 2 for s in plan.sessions)
        assert sorted(plan.classes_seen(3)) == classes
        assert plan.classes_seen(3) != classes, "the class order is a seeded permutation"
        assert plan.sessions == SessionPlan("urbansound8k", scratch / "data", 42).sessions
        assert any(
            SessionPlan("urbansound8k", scratch / "data", seed).sessions != plan.sessions
            for seed in (1, 2, 3)
        )
        assert prompt_of("dog_bark") == "a sound of a dog bark."
        assert plan.prompts_seen(1) == [prompt_of(name) for name in plan.sessions[0]]
        train, test = plan.train_triples(1), plan.test_triples(1)
        assert len(train) == 2 * 8 * 2 and len(test) == 2 * 2 * 2, (
            "folds 1 to 8 train, folds 9 and 10 test"
        )
        assert all("/fold9/" in t[1] or "/fold10/" in t[1] for t in test)
        assert not any("/fold9/" in t[1] or "/fold10/" in t[1] for t in train)
        memory, current = plan.fitting_triples(3, memory_size=8, current_draw=6)
        test_paths = {t[1] for k in (1, 2, 3) for t in plan.test_triples(k)}
        assert not test_paths & {t[1] for t in memory + current}, "the fit never reads a test clip"
        assert {t[2][0] for t in memory} == set(plan.prompts_seen(2)), "memory: the sessions before"
        assert {t[2][0] for t in current} == {prompt_of(n) for n in plan.sessions[2]}
        assert len(memory) == 8 and len(current) == 6
        assert plan.fitting_triples(1, 8, 6)[0] == [], "no memory at the first session"
        pools = {
            "a": [(None, f"a{i}", ["a"]) for i in range(10)],
            "b": [(None, f"b{i}", ["b"]) for i in range(10)],
        }
        big, small = audio_draw(pools, 8, 42), audio_draw(pools, 4, 42)
        assert {t[1] for t in small} < {t[1] for t in big} and [t[1][0] for t in big].count(
            "a"
        ) == 4
        assert [t[1] for t in big if t[1][0] == "a"] != ["a0", "a1", "a2", "a3"], (
            "a seeded permutation per class"
        )
        assert big == audio_draw(pools, 8, 42) != audio_draw(pools, 8, 7)

        small_cfg = {
            "benchmark": "urbansound8k",
            "data_root": str(scratch / "data"),
            "seed": 42,
            "memory_size": 4,
            "current_draw": 4,
            "alpha_batch_size": 32,
            "num_workers": 0,
            "output_root": str(scratch / "none"),
        }
        raises(
            ValueError,
            lambda: fit_task(small_cfg, 1, "alphawise", "cpu"),
            "fewer than alpha_batch_size",
        )
        raises(
            ValueStop,
            lambda: fit_task(small_cfg, 1, "wiseft", "cpu"),
            "'wiseft' is not a fit method",
            "The fit method is alphawise",
        )

        rows = [
            {"method": "ft", "train_task": t, "eval_task": 1, "n_test": 10, "acc": acc}
            for t, acc in ((1, 0.9), (2, 0.5), (3, 0.3))
        ]
        write_results(rows, scratch / "summary/results.csv")
        table, _ = quiet(audio_main.do_summarize, {"output_root": str(scratch / "summary")})
        assert table.splitlines()[2] == "| ft | 0.3000 | 0.5667 |", (
            "last is the largest session in the table"
        )

        # The data-free merges, on state dicts written the way the trajectories write them.
        init = {"audio.w": torch.zeros(3), "text.w": torch.ones(2), "steps": torch.tensor(0)}
        un = {
            "audio.w": torch.tensor([4.0, 0.0, -1.0]),
            "text.w": torch.ones(2),
            "steps": torch.tensor(5),
        }
        reg = {
            "audio.w": torch.tensor([1.0, 2.0, -3.0]),
            "text.w": torch.ones(2),
            "steps": torch.tensor(6),
        }
        torch.save(init, scratch / "init.pth")
        for method, state in (("ft", un), ("ewc", reg)):
            (scratch / "out" / method / "task_1").mkdir(parents=True)
            torch.save(state, scratch / "out" / method / "task_1/model_weights.pth")
        cfg = {"output_root": str(scratch / "out"), "init_checkpoint": str(scratch / "init.pth")}
        quiet(merge_tasks, cfg, [1], ["wiseft", "magmax"])
        blend = torch.load(scratch / "out/wiseft/task_1/model_weights.pth", weights_only=True)
        assert blend["audio.w"].tolist() == [2.5, 1.0, -2.0] and int(blend["steps"]) == 6
        magmax = torch.load(scratch / "out/magmax/task_1/model_weights.pth", weights_only=True)
        assert magmax["audio.w"].tolist() == [4.0, 2.0, -3.0] and magmax["text.w"].tolist() == [
            1.0,
            1.0,
        ]
        raises(
            ValueStop,
            lambda: merge_tasks(cfg, [1], ["average"]),
            "'average' is not a merge method",
            "The merge methods are wiseft and magmax",
        )


def test_audio_fit_hands_on_its_settings_and_writes_its_files():
    """``fit_task`` with the blend and the fitter replaced: what it builds them from, what it
    fits on, and the two files it writes."""
    seen = {}

    class Blend:
        def __init__(self, endpoint_un, endpoint_reg, *, init_alpha, device):
            seen.update(un=Path(endpoint_un), reg=Path(endpoint_reg), init_alpha=init_alpha)
            self.beta = nn.ParameterDict(
                {
                    "audio#w": nn.Parameter(torch.tensor(0.0)),
                    "audio#b": nn.Parameter(torch.tensor(1.0)),
                }
            )
            # Two different endpoints, which the fit compares for its line on equal ones.
            self.base = nn.Linear(1, 1)
            self.state_dict_reg = self.base.state_dict()
            self.state_dict_un = {name: value + 1 for name, value in self.state_dict_reg.items()}

        def alphas(self):
            return {
                name.replace("#", "."): torch.sigmoid(logit) for name, logit in self.beta.items()
            }

        def eval(self):
            return self

        def materialize(self):
            return {"audio.w": torch.ones(2)}

        def alpha_report(self):
            return {"all": {"mean": 0.6}}

    class Fitter:
        def __init__(self, model, *, directions, lr):
            seen.update(directions=directions, lr=lr)

        def run(self, loader, epochs):
            seen.update(
                epochs=epochs,
                batch=loader.batch_size,
                clips=list(loader.dataset.samples),
                prompts=list(loader.dataset.text_classes),
                drop_last=loader.drop_last,
            )

    classes = ["air_conditioner", "car_horn", "dog_bark", "drilling"]
    with repository_stand_in() as scratch:
        root = urbansound_like(scratch / "data", classes)
        cfg = {
            "benchmark": "urbansound8k",
            "data_root": str(root),
            "output_root": str(scratch / "out"),
            "seed": 42,
            "memory_size": 6,
            "current_draw": 4,
            "alpha_batch_size": 4,
            "num_workers": 0,
            "alpha_lr": 0.01,
            "alpha_epochs": 7,
            "init_alpha": 0.25,
        }
        plan = SessionPlan("urbansound8k", root, 42)
        with_stubs = {"TensorWiseInterpolation": Blend, "CoefficientFitter": Fitter}
        saved = {name: getattr(audio_fuse, name) for name in with_stubs}
        for name, value in with_stubs.items():
            setattr(audio_fuse, name, value)
        try:
            written, _ = quiet(fit_task, cfg, 2, "alphawise", "cpu")
        finally:
            for name, value in saved.items():
                setattr(audio_fuse, name, value)
        out = scratch / "out"
        assert seen["un"] == out / "ft/task_2/model_weights.pth", "alpha weights the ft endpoint"
        assert seen["reg"] == out / "ewc/task_2/model_weights.pth"
        assert (seen["init_alpha"], seen["directions"], seen["lr"], seen["epochs"]) == (
            0.25,
            "a2t",
            0.01,
            7,
        )
        assert seen["batch"] == 4 and seen["drop_last"] and len(seen["clips"]) == 6 + 4
        assert seen["prompts"] == plan.prompts_seen(2), "the candidates are the classes seen so far"
        memory, current = plan.fitting_triples(2, 6, 4)
        assert seen["clips"] == memory + current
        assert written == out / "alphawise/task_2/model_weights.pth"
        assert torch.load(written, weights_only=True)["audio.w"].tolist() == [1.0, 1.0]
        stored = torch.load(written.with_name("learned_alphas.pth"), weights_only=True)
        assert stored["endpoints"] == {"plastic": "ft", "stable": "ewc"} and stored["task"] == 2
        assert (
            abs(stored["alphas"]["audio.w"] - 0.5) < 1e-6 and stored["report"]["all"]["mean"] == 0.6
        )
        assert read_alphas(written.with_name("learned_alphas.pth"), 2)["audio#w"] == 0.5, (
            "the coefficient file is the one the profile reader reads"
        )


class Tower(nn.Module):
    """The forward the audio benchmark's loss calls: ``model(audio, None, text, indices)``."""

    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.tensor([1.0, -1.0]))

    def forward(self, audio, image, text, indices):
        return None, (self.w * audio.mean(dim=0)).sum()


def test_audio_ewc_and_session_training():
    model, device = Tower(), torch.device("cpu")

    class Batches(list):
        dataset = range(8)  # the clips behind the batches, which the session counts

    batches = Batches(
        [([torch.tensor([1.0, 2.0])], None, ["a"]), ([torch.tensor([3.0, 0.0])], None, ["b"])]
    )
    fisher = audio_train.estimate_fisher(model, batches, device, max_batches=2)
    assert torch.allclose(fisher["w"], torch.tensor([5.0, 2.0]), atol=1e-6), (
        "the mean squared gradient"
    )
    ewc = audio_train.EWC(scaling=10.0, fisher_batches=2)
    ewc.consolidate(model, batches, device)
    first_anchor = model.w.detach().clone()
    with torch.no_grad():
        model.w.add_(torch.tensor([1.0, 1.0]))
    assert abs(ewc.penalty(model).item() - 10.0 * (5.0 + 2.0)) < 1e-4, (
        "scaling * sum F (theta - anchor)^2"
    )
    ewc.consolidate(model, batches[:1], device)
    second_anchor = model.w.detach().clone()
    with torch.no_grad():
        model.w.add_(torch.tensor([0.5, -2.0]))
    model.zero_grad()
    ewc.penalty(model).backward()
    f1, f2 = torch.tensor([5.0, 2.0]), torch.tensor([1.0, 4.0])
    separate = (
        10.0
        * 2
        * (f1 * (model.w.detach() - first_anchor) + f2 * (model.w.detach() - second_anchor))
    )
    assert torch.allclose(model.w.grad, separate, atol=1e-3), (
        "one Fisher and one anchor per parameter pull as the sum of every session's quadratic"
    )
    restored = audio_train.EWC(scaling=10.0, fisher_batches=2)
    restored.load_state_dict(ewc.state_dict(), device)
    assert abs(restored.penalty(model).item() - ewc.penalty(model).item()) < 1e-5

    cfg = {
        "optimizer": "adam",
        "lr": 0.1,
        "weight_decay": 0.0,
        "amp": False,
        "epochs": 2,
        "batch_size": 4,
    }
    before = model.w.detach().clone()
    _, printed = quiet(audio_train.train_session, cfg, model, batches, None, device)
    assert not torch.equal(model.w.detach(), before) and "epoch 2/2" in printed

    few = Batches()
    few.dataset = range(3)
    raises(
        ValueError,
        lambda: audio_train.train_session(cfg, model, few, None, device),
        "fewer than batch_size",
    )

    # Adam moves a weight by about the learning rate per step whatever the size of the gradient,
    # so the penalty shows as a pull back toward the anchor, not as a weight that stays put.
    held, free = Tower(), Tower()
    strong = audio_train.EWC(scaling=1.0e6, fisher_batches=2)
    strong.consolidate(held, batches, device)
    anchor = held.w.detach().clone()
    quiet(audio_train.train_session, cfg, held, batches, strong, device)
    quiet(audio_train.train_session, cfg, free, batches, None, device)
    drift_held = float((held.w.detach() - anchor).abs().max())
    drift_free = float((free.w.detach() - anchor).abs().max())
    assert drift_held < 0.5 * drift_free, ("the penalty reaches the loss", drift_held, drift_free)

    class Named(nn.Module):
        def __init__(self):
            super().__init__()
            self.audio = nn.Linear(2, 2)
            self.visual = nn.Linear(2, 2)
            self.transformer = nn.Linear(2, 2)
            self.logit_scale_at = nn.Parameter(torch.zeros(()))
            self.logit_scale_ai = nn.Parameter(torch.zeros(()))

    named = Named()
    audio_train.set_trainable(named)
    assert {n for n, p in named.named_parameters() if p.requires_grad} == {
        "audio.weight",
        "audio.bias",
        "logit_scale_at",
    }, "the audio tower and the audio-text temperature train"
    raises(
        ValueStop,
        lambda: audio_train.train_session(
            {**cfg, "optimizer": "sgd"}, model, batches, None, device
        ),
        "optimizer is 'sgd'",
        "It must be one of adam, adamw",
        "--set optimizer=adam",
    )
    raises(
        ValueStop,
        lambda: image_train.build_optimizer(named, name="rmsprop"),
        "optimizer is 'rmsprop'",
        "It must be one of adamw, sgd",
        "--set optimizer=adamw",
    )
    assert isinstance(image_train.build_optimizer(named, name="sgd"), torch.optim.SGD)
    assert isinstance(image_train.build_optimizer(named), torch.optim.AdamW), "the default"


if __name__ == "__main__":
    test_flat_configuration()
    test_task_split_and_fitting_set()
    test_corpora_and_preprocessing()
    test_files_the_image_reader_leaves_out_are_counted()
    test_results_table()
    test_image_ewc()
    if vocabulary_missing():
        print(
            f"the tokenizer test is skipped: the vocabulary {BPE_VOCAB} is not under {assets_dir()}"
        )
    else:
        test_tokenizer_truncates_long_text()
    test_clip_helpers_and_merges()
    test_image_benchmark_end_to_end()
    test_audio_session_plan_and_merges()
    test_audio_fit_hands_on_its_settings_and_writes_its_files()
    test_audio_ewc_and_session_training()
    print(
        "class-incremental OK: the flat configuration, the task split and the fitting set, both "
        "corpus readers, a line that counts the files left out, "
        "the results table, both EWC variants, the merges, the image benchmark "
        "end to end on its tiny CLIP, the audio session plan, its fit and its session loop"
    )
