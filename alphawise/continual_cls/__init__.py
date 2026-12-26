"""Class-incremental image classification with CLIP (CIFAR-100, ImageNet-R).

This subpackage produces the CIFAR-100 and ImageNet-R columns of Table 5 of the paper under
the protocol of its Appendix J, which is the standard protocol of continual learning with
pretrained backbones (L2P, DualPrompt, CODA-Prompt, MagMax, CoFiMA). A dataset's classes are
split into equal tasks, the model is trained on them in sequence, and after each task it is
scored by zero-shot classification over every class seen so far, with
``"a photo of a {class name}."`` as the classifier and no task identity. Training follows the
MagMax recipe, in which only the image encoder is fine-tuned, against the frozen zero-shot
head of the current task's classes, with cross-entropy. Five models are produced per task from
one OpenAI CLIP initialization (ViT-B/16, or ViT-L/14 through backbone_checkpoint): sequential
fine-tuning, EWC, their fixed blend with alpha=0.5 (WiSE-FT), MagMax selection on their two
task vectors, and the tensor-wise learned coefficients of AlphaWiSE. The backbone, EWC, the
interpolation module, and the blend arithmetic are reused from
:mod:`alphawise.continual_clip` and :mod:`alphawise.fusion`. This subpackage adds the
benchmarks, the zero-shot head, the task loop, the fitting set, and evaluation.

Run ``python -m alphawise.continual_cls smoke`` for the offline end-to-end check.
"""

from .config import DEFAULTS, load_config

__all__ = ["DEFAULTS", "load_config"]
