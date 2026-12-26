# Backbone initializations

These files are not in the repository. Every one comes from a public source, and
`scripts/fetch_assets.py` downloads it and checks it against the SHA-256 embedded in the script, so a
truncated or substituted file is caught rather than loaded:

```bash
python scripts/fetch_assets.py                          # the three files of the AudioCLIP backbone
python scripts/fetch_assets.py ViT-B-16.pt ViT-L-14.pt  # also the CLIP backbones of Table 5
python scripts/fetch_assets.py --dry-run                # list every file, its state, and its source
```

A file already present is verified and not downloaded again. To use a directory that already holds
the files, point the resolver at it:

```bash
export ALPHAWISE_ASSETS=/path/to/your/weights
```

`ALPHAWISE_ASSET_BASE_URL`, when set, replaces every source below with `<base url>/<name>`, for a mirror
that stores the files in the same layout as this directory, with `ViT_CLIP.pt` already saved as its
state dict.

| File | Source | Loaded by | SHA-256 |
|---|---|---|---|
| `ViT_CLIP.pt` | OpenAI CLIP [ViT-B/32](https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt), saved as its state dict | Image and text encoders of the AudioCLIP backbone | `faef2d59b2081a61c1aef4b79ad5a67ae41e5af993e34898908903aeb6b551a3` (over the tensors) |
| `ESRNXFBSP.pt` | [AudioCLIP release v0.1](https://github.com/AndreyGuzhov/AudioCLIP/releases/download/v0.1/ESRNXFBSP.pt) | Audio encoder of the AudioCLIP backbone | `acfcc6b0a0f07025cc660ed6dcf9b5a05fbd7c8ebf65edaa0a81d88a92ff6834` |
| `bpe_simple_vocab_16e6.txt.gz` | [AudioCLIP release v0.1](https://github.com/AndreyGuzhov/AudioCLIP/releases/download/v0.1/bpe_simple_vocab_16e6.txt.gz) | Text tokenizer of every model | `924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a` |
| `ViT-B-16.pt` | OpenAI CLIP [ViT-B/16](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt) | CIFAR-100 and ImageNet-R, upper block of Table 5 | `5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f` |
| `ViT-L-14.pt` | OpenAI CLIP [ViT-L/14](https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt) | CIFAR-100 and ImageNet-R, middle block of Table 5 | `b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836` |

`ViT_CLIP.pt` is the state dict of OpenAI's TorchScript ViT-B/32 checkpoint, saved unchanged
(float16 weights, float32 embeddings and norms). The script checks the downloaded TorchScript file
against the SHA-256 in its URL before it loads it. `torch.save` does not write byte-identical archives
for identical tensors, so `ViT_CLIP.pt` is verified by a digest over the name, dtype, shape, and bytes
of every tensor rather than over the file. The other files are verified byte for byte.

A command that needs a missing file stops with one message, which names the file and
`scripts/fetch_assets.py`. Python code that imports the package gets the same message as a
`FileNotFoundError`. The terms of each file are in [licenses/README.md](../licenses/README.md).

## What is not here

Trained checkpoints, meaning the per-phase continual-learning endpoints and the fused models, are not
distributed. [checkpoints/README.md](../checkpoints/README.md) describes the layout the pipeline
expects when you train your own.
