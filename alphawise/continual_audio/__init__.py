"""Class-incremental audio classification on the paper's AudioCLIP, following PACE.

This subpackage produces the UrbanSound8K columns of Table 5 of the paper (Appendix J). The
benchmark has 5 sessions of 2 classes under the protocol of PACE (Li, Zhou, and Wang, "PACE:
Pretrained Audio Continual Learning", ICLR 2026) and is scored after every session by
zero-shot audio-to-text classification over the classes seen so far. Five methods share one
initialization: sequential fine-tuning (``ft``), EWC (``ewc``), their fixed blend at 0.5
(``wiseft``), MagMax selection on their two task vectors (``magmax``), and the paper's
tensor-wise coefficients (``alphawise``). The blend, the coefficient fitter, and the ranking
code are the paper's own, reused unchanged. This subpackage adds the corpus, the session
protocol, a minimal EWC for the audio-text training loop, and the driver.

Run ``python -m alphawise.continual_audio smoke`` for the offline end-to-end check.
"""

from .config import DEFAULTS, load_config

__all__ = ["DEFAULTS", "load_config"]
