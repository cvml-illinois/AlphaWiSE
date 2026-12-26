"""CLIP components of the class-incremental benchmarks of Table 5 of the paper.

:mod:`alphawise.continual_cls` (CIFAR-100 and ImageNet-R) builds on the OpenAI CLIP backbone
and tokenizer, CLIP's image preprocessing, EWC, the class-balanced quota, the optimizer, the
tensor-wise interpolation of two CLIP checkpoints, and the writer of fused checkpoints with
their coefficient files. :mod:`alphawise.continual_audio` shares the flat configuration
loader, the class-balanced quota, and the rules of :mod:`alphawise.continual_clip.stages`,
which the stages of both benchmarks follow for existing results, the class split of an
output folder, and the folders of a smoke run. The interpolation arithmetic is reused
verbatim from :mod:`alphawise.fusion.blend`. The package imports nothing at load time, so
the audio benchmark can use its configuration loader without the CLIP stack.
"""
