# Third-party code, weights, and datasets

## Vendored code

The backbone code is vendored from [AudioCLIP](https://github.com/AndreyGuzhov/AudioCLIP) rather
than installed as a package, so the changes this repository needs (most of all GroupNorm in place of
BatchNorm in the audio encoder, which makes weight-space interpolation well defined) stay visible in
the source. AudioCLIP carries its own modified copy of [OpenAI CLIP](https://github.com/openai/CLIP).
Every vendored file opens with a notice of its origin and license, and the license texts are
in this directory:

| File | License | Copyright |
|---|---|---|
| [`LICENSE-AudioCLIP`](LICENSE-AudioCLIP) | MIT | Copyright (c) 2021 Andrey Guzhov |
| [`LICENSE-OpenAI-CLIP`](LICENSE-OpenAI-CLIP) | MIT | Copyright (c) 2021 OpenAI |
| [`LICENSE-torchvision`](LICENSE-torchvision) | BSD 3-Clause | Copyright (c) Soumith Chintala 2016 |

"Modified" compares each file with its AudioCLIP original.

| Path | Upstream file | License | Modified |
|---|---|---|---|
| `alphawise/models/audioclip.py` | AudioCLIP `model/audioclip.py` | MIT (AudioCLIP) | Yes. `bn_to_ln` and the `layernorm_audio` switch replace every BatchNorm2d of the audio encoder with GroupNorm. A trained checkpoint loads strictly. Without one, the image and text encoders load from `clip_model_pth` (`ViT_CLIP.pt`) and the audio encoder from `ESRNXFBSP.pt`. Asset paths come from `alphawise.utils.paths`. The class-weight hook and the status prints are removed. |
| `alphawise/models/clip/clip.py` | AudioCLIP `model/clip/clip.py`, adapted from OpenAI CLIP `clip/clip.py` | MIT (AudioCLIP, OpenAI CLIP) | Yes. The tokenizer import is package-relative. The tokenizer is built on first use, so importing the package does not need the vocabulary file. |
| `alphawise/models/clip/model.py` | AudioCLIP `model/clip/model.py`, adapted from OpenAI CLIP `clip/model.py` | MIT (AudioCLIP, OpenAI CLIP) | No. The code equals AudioCLIP's copy, which differs from OpenAI's (for example in the `logit_scale` initialization). |
| `alphawise/models/clip/__init__.py` | AudioCLIP `model/clip/__init__.py` | MIT (AudioCLIP, OpenAI CLIP) | No. |
| `alphawise/models/__init__.py` | AudioCLIP `model/__init__.py` | MIT (AudioCLIP) | No. |
| `alphawise/models/esresnet/__init__.py` | AudioCLIP `model/esresnet/__init__.py` | MIT (AudioCLIP) | No. |
| `alphawise/models/esresnet/attention.py` | AudioCLIP `model/esresnet/attention.py` | MIT (AudioCLIP) | No. |
| `alphawise/models/esresnet/base.py` | AudioCLIP `model/esresnet/base.py` | MIT (AudioCLIP). The ResNet building blocks marked `CREDITS` come from [torchvision](https://github.com/pytorch/vision), BSD 3-Clause | Yes. Package-relative imports. `load_pretrained` drops the `fc.*` and `window` entries of the pretrained state and loads with `strict=False`. Status prints are removed, and a partial-load error is issued as a warning. |
| `alphawise/models/esresnet/fbsp.py` | AudioCLIP `model/esresnet/fbsp.py` | MIT (AudioCLIP) | Yes. Package-relative imports. |
| `alphawise/utils/simple_tokenizer.py` | AudioCLIP `utils/simple_tokenizer.py`, adapted from OpenAI CLIP `clip/simple_tokenizer.py` | MIT (AudioCLIP, OpenAI CLIP) | Yes. The vocabulary path comes from `alphawise.utils.paths` and is resolved on first use. |
| `alphawise/utils/transforms.py` | AudioCLIP `utils/transforms.py` | MIT (AudioCLIP) | Yes. Imports `alphawise._interfaces` instead of `ignite_trainer`. The error message of `frame_signal` names the expected and the given window length in that order. |
| `alphawise/_interfaces.py` | AudioCLIP `ignite_trainer/_interfaces.py` | MIT (AudioCLIP) | Yes. Imports merged and a module docstring added. Importing the upstream `ignite_trainer` package would also import pytorch-ignite and visdom. |

## Pretrained weights

No weights are redistributed here. `python scripts/fetch_assets.py` downloads the files below from
their sources, writes `ViT_CLIP.pt` as the state dict of OpenAI's ViT-B/32 checkpoint, and verifies
every file against its SHA-256 (see [assets/README.md](../assets/README.md)). The first three files
are fetched by default, and the two image backbones are fetched by name.

| File | Source | Terms | Loaded by |
|---|---|---|---|
| `ViT_CLIP.pt` | OpenAI CLIP ViT-B/32 (`ViT-B-32.pt`), converted to its state dict | OpenAI CLIP repository, MIT | Image and text encoders of the AudioCLIP backbone |
| `ESRNXFBSP.pt` | AudioCLIP release v0.1 | AudioCLIP repository, MIT | Audio encoder of the AudioCLIP backbone |
| `bpe_simple_vocab_16e6.txt.gz` | AudioCLIP release v0.1, byte-identical to the file in OpenAI CLIP | OpenAI CLIP and AudioCLIP repositories, MIT | Text tokenizer of every model |
| `ViT-B-16.pt` | OpenAI CLIP ViT-B/16 | OpenAI CLIP repository, MIT | CIFAR-100 and ImageNet-R, upper block of Table 5 |
| `ViT-L-14.pt` | OpenAI CLIP ViT-L/14 | OpenAI CLIP repository, MIT | CIFAR-100 and ImageNet-R, middle block of Table 5 |

## Datasets

No dataset ships with this repository, and no code downloads one. You obtain each from its source
under its terms and point the pipeline at it (see [data/README.md](../data/README.md) and the
benchmark run scripts in `scripts/`).

| Dataset | Used by | Source | Terms |
|---|---|---|---|
| AudioSet | The continual AudioSet benchmark | [Google](https://research.google.com/audioset/download.html), metadata referencing YouTube videos | Dataset CC BY 4.0, ontology CC BY-SA 4.0. The audio and video are YouTube content and are not redistributed. The benchmark splits are derived in code from the ontology and the segment CSVs. |
| CIFAR-100 | Table 5 | [University of Toronto](https://www.cs.toronto.edu/~kriz/cifar.html) | No license stated. The authors ask users to cite Krizhevsky (2009), "Learning Multiple Layers of Features from Tiny Images". |
| ImageNet-R | Table 5 | [hendrycks/imagenet-r](https://github.com/hendrycks/imagenet-r) | The repository is under the MIT License (Copyright (c) 2020 Dan Hendrycks). It states no separate terms for the images. |
| UrbanSound8K | Table 5 | [Urban Sound Datasets](https://urbansounddataset.weebly.com/urbansound8k.html) | CC BY-NC 3.0, non-commercial use only, as stated on the dataset's [home page](https://urbansounddataset.weebly.com/index.html). Its Zenodo record lists CC BY-NC 4.0. |
