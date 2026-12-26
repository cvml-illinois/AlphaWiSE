"""The shipped backbone: 499 parameter tensors, 152 image, 149 text, 195 audio and 3
temperatures, the count configs/fusion/_base.yaml expects and the coefficient profile reads;
a checkpoint saved with the prefix of a DDP wrapper loads into it; and the blend builds on it
with one coefficient per tensor. Skipped when the backbone assets are not fetched.

    python tests/paper/test_backbone.py      (or: python -m pytest tests)
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch  # noqa: E402

from alphawise.analysis import coefficients  # noqa: E402
from alphawise.config import load  # noqa: E402
from alphawise.fusion import TensorWiseBlend  # noqa: E402
from alphawise.models.factory import (  # noqa: E402
    COEFFICIENTS_PER_BRANCH,
    NUM_COEFFICIENTS,
    branch_of,
    build_audioclip,
)
from alphawise.utils.paths import assets_dir  # noqa: E402

ASSETS = ("ViT_CLIP.pt", "ESRNXFBSP.pt")


def assets_missing() -> bool:
    return not all((assets_dir() / name).exists() for name in ASSETS)


def test_backbone_coefficients():
    if assets_missing():
        try:
            import pytest
        except ImportError:
            return
        pytest.skip(f"backbone assets {ASSETS} not under {assets_dir()}")
    model = build_audioclip()
    counts = {branch: 0 for branch in COEFFICIENTS_PER_BRANCH}
    for name, _ in model.named_parameters():
        counts[branch_of(name)] += 1
    assert counts == {"image": 152, "text": 149, "audio": 195, "temperature": 3}, counts
    expected = load("fusion/_base.yaml", env={})["fusion.expected_coefficients"]
    assert sum(counts.values()) == NUM_COEFFICIENTS == coefficients.NUM_COEFFICIENTS == expected
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "ddp.pth"
        torch.save(
            {"model_state_dict": {f"module.{k}": v for k, v in model.state_dict().items()}}, path
        )
        loaded = build_audioclip(path)
    assert all(
        torch.equal(value, loaded.state_dict()[name]) for name, value in model.state_dict().items()
    )
    # No parameter of the backbone is tied to another and its state dict holds parameters and
    # buffers only, so the blend accepts two of its checkpoints.
    fused = TensorWiseBlend(model, model.state_dict(), loaded.state_dict(), expected_count=expected)
    assert fused.num_coefficients() == expected


if __name__ == "__main__":
    if assets_missing():
        print(f"backbone skipped: the assets {ASSETS} are not under {assets_dir()}")
    else:
        test_backbone_coefficients()
        print(
            "backbone OK: 499 tensors split 152 / 149 / 195 / 3, the count of "
            "fusion.expected_coefficients; a checkpoint with a DDP prefix loads; the blend "
            "builds on two checkpoints of it"
        )
