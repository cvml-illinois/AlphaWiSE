"""CLIP's image preprocessing, shared by training, the coefficient fit, and evaluation."""

from __future__ import annotations

from torchvision import transforms

#: CLIP's published normalization, identical for train and eval.
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def image_transforms(train: bool, resolution: int = 224) -> transforms.Compose:
    """Return CLIP's preprocessing. Training adds a random resized crop and a horizontal flip, and
    evaluation uses the deterministic resize and center crop that CLIP evaluates with."""
    normalize = transforms.Normalize(CLIP_MEAN, CLIP_STD)
    if train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    resolution, scale=(0.7, 1.0), interpolation=transforms.InterpolationMode.BICUBIC
                ),
                transforms.RandomHorizontalFlip(),
                transforms.Lambda(lambda im: im.convert("RGB")),
                transforms.ToTensor(),
                normalize,
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(resolution),
            transforms.Lambda(lambda im: im.convert("RGB")),
            transforms.ToTensor(),
            normalize,
        ]
    )
