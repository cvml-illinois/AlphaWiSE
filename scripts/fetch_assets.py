"""Fetch and verify the pretrained backbones and the tokenizer vocabulary.

Every file comes from a public source and is checked against a SHA-256 embedded below, so a
truncated or substituted file is caught here rather than deep inside model construction.

    python scripts/fetch_assets.py                          # the files of the AudioCLIP backbone
    python scripts/fetch_assets.py ViT-B-16.pt ViT-L-14.pt  # also the CLIP backbones of Table 5
    python scripts/fetch_assets.py --dry-run                # list every file, its state and source

A file already on disk is verified and never downloaded again. A missing file is downloaded
under a temporary name and takes its final name only after it has been verified, so an
interrupted or corrupt transfer never leaves a file that later runs would load. A symlink is
verified like a regular file. A dangling symlink counts as missing, and a download replaces
the link itself.

``ViT_CLIP.pt`` is OpenAI's ViT-B/32 TorchScript checkpoint saved as a plain state dict. The
tool downloads the TorchScript file, checks it against the digest in its URL, and saves its
state dict unchanged (float16 weights, float32 embeddings and norms). ``torch.save`` does not
write byte-identical archives for identical tensors, so this file is verified by a digest over
its tensors rather than over its bytes.

``ALPHAWISE_ASSETS`` (or ``--assets-dir``) selects the directory. ``ALPHAWISE_ASSET_BASE_URL``,
when set, replaces every public source by ``<base url>/<name>``. The base URL is a mirror that
stores the files in the same layout as the assets directory, with ``ViT_CLIP.pt`` already
converted. A mirrored file is verified like any other.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import os
import shutil
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alphawise.utils.checks import run_command  # noqa: E402
from alphawise.utils.paths import assets_dir  # noqa: E402

BASE_URL_VAR = "ALPHAWISE_ASSET_BASE_URL"
AUDIOCLIP_RELEASE = "https://github.com/AndreyGuzhov/AudioCLIP/releases/download/v0.1"
# The timeout applies to the connection and to every read, so a host that stops answering
# fails the transfer instead of hanging it.
DOWNLOAD_TIMEOUT_SECONDS = 60

# OpenAI publishes each CLIP checkpoint under the SHA-256 of its own file.
VIT_B32_SHA256 = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
VIT_B16_SHA256 = "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f"
VIT_L14_SHA256 = "b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836"


def openai_clip_url(sha256: str, filename: str) -> str:
    return f"https://openaipublic.azureedge.net/clip/models/{sha256}/{filename}"


@dataclass(frozen=True)
class Asset:
    """One file of the assets directory, where it comes from and what loads it."""

    url: str
    #: SHA-256 of the file, or of its tensors (:func:`tensor_digest`) for a converted file.
    sha256: str
    used_by: str
    #: Set when ``url`` serves a TorchScript archive that is saved here as its state dict.
    #: The download itself must then have this SHA-256.
    source_sha256: str | None = None


ASSETS = {
    "ViT_CLIP.pt": Asset(
        openai_clip_url(VIT_B32_SHA256, "ViT-B-32.pt"),
        "faef2d59b2081a61c1aef4b79ad5a67ae41e5af993e34898908903aeb6b551a3",
        "image and text encoders of the AudioCLIP backbone",
        source_sha256=VIT_B32_SHA256,
    ),
    "ESRNXFBSP.pt": Asset(
        f"{AUDIOCLIP_RELEASE}/ESRNXFBSP.pt",
        "acfcc6b0a0f07025cc660ed6dcf9b5a05fbd7c8ebf65edaa0a81d88a92ff6834",
        "audio encoder of the AudioCLIP backbone",
    ),
    "bpe_simple_vocab_16e6.txt.gz": Asset(
        f"{AUDIOCLIP_RELEASE}/bpe_simple_vocab_16e6.txt.gz",
        "924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a",
        "text tokenizer of every model",
    ),
    "ViT-B-16.pt": Asset(
        openai_clip_url(VIT_B16_SHA256, "ViT-B-16.pt"),
        VIT_B16_SHA256,
        "CIFAR-100 and ImageNet-R, upper block of Table 5",
    ),
    "ViT-L-14.pt": Asset(
        openai_clip_url(VIT_L14_SHA256, "ViT-L-14.pt"),
        VIT_L14_SHA256,
        "CIFAR-100 and ImageNet-R, middle block of Table 5",
    ),
}

#: What a bare run fetches: every file the AudioSet pipeline and the UrbanSound8K benchmark
#: load. The CLIP backbones of the image benchmarks are fetched by name.
DEFAULT = ("ViT_CLIP.pt", "ESRNXFBSP.pt", "bpe_simple_vocab_16e6.txt.gz")


class DownloadError(RuntimeError):
    """A download that was attempted and did not yield a verified file."""


def file_digest(path: Path) -> str:
    """Return the SHA-256 of a file.

    The file is read in blocks so a large checkpoint never lands in memory whole.
    """
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def tensor_digest(path: Path) -> str:
    """Return the SHA-256 over the name, dtype, shape, and bytes of every tensor, in name order."""
    state_dict = torch.load(path, map_location="cpu", weights_only=True)
    sha = hashlib.sha256()
    for name in sorted(state_dict):
        tensor = state_dict[name].contiguous()
        sha.update(f"{name}:{tensor.dtype}:{tuple(tensor.shape)}\n".encode())
        sha.update(tensor.reshape(-1).view(torch.uint8).numpy())
    return sha.hexdigest()


def asset_digest(asset: Asset, path: Path) -> str:
    """Return the digest that ``asset.sha256`` is compared with.

    An unreadable state dict never matches.
    """
    if asset.source_sha256 is None:
        return file_digest(path)
    try:
        return tensor_digest(path)
    except Exception as error:  # a truncated or foreign file must be reported, not crash the run
        return f"unreadable ({type(error).__name__}: {error})"


def source_of(name: str, asset: Asset) -> str:
    """Return where a missing file would come from, as printed by the dry run."""
    mirror = os.environ.get(BASE_URL_VAR)
    if mirror:
        return f"{mirror.rstrip('/')}/{name}"
    if asset.source_sha256 is not None:
        return f"{asset.url}, converted to a state dict"
    return asset.url


def download(url: str, target: Path) -> None:
    """Stream ``url`` to ``target`` and raise :class:`DownloadError` if the transfer fails."""
    print(f"fetching {url}", flush=True)
    try:
        with (
            urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_SECONDS) as source,
            target.open("wb") as out,
        ):
            shutil.copyfileobj(source, out, 1 << 20)
    except (OSError, http.client.HTTPException) as error:
        raise DownloadError(f"could not download {url} ({error})") from error


def convert_torchscript(source: Path, target: Path) -> None:
    """Save the state dict of a TorchScript archive with ``torch.save``, dtypes unchanged."""
    torch.save(torch.jit.load(str(source), map_location="cpu").state_dict(), target)


def fetch(name: str, asset: Asset, directory: Path) -> None:
    """Download one missing asset to a temporary file and rename it to its final name only after
    its checksum has been verified."""
    directory.mkdir(parents=True, exist_ok=True)
    partial = directory / f"{name}.partial"
    mirror = os.environ.get(BASE_URL_VAR)
    try:
        if mirror:
            download(f"{mirror.rstrip('/')}/{name}", partial)
        elif asset.source_sha256 is not None:
            # The TorchScript archive is checked before torch.jit.load executes any of it.
            source = directory / f"{name}.source.partial"
            try:
                download(asset.url, source)
                if file_digest(source) != asset.source_sha256:
                    raise DownloadError(f"{asset.url} does not have SHA-256 {asset.source_sha256}")
                print(f"converting {asset.url.rsplit('/', 1)[-1]} to {name}", flush=True)
                convert_torchscript(source, partial)
            finally:
                source.unlink(missing_ok=True)
        else:
            download(asset.url, partial)
        actual = asset_digest(asset, partial)
        if actual != asset.sha256:
            raise DownloadError(
                f"{name} has digest {actual} after download, expected {asset.sha256}"
            )
        os.replace(partial, directory / name)
    finally:
        partial.unlink(missing_ok=True)


def run(directory: Path, names: list[str], dry_run: bool) -> int:
    """Verify every named asset and, unless ``dry_run`` is set, fetch the missing ones.

    The function returns 0 only when every named asset is verified. Every asset is reported
    before the return, so one run names every problem. A file on disk whose digest differs is
    reported and left in place, never overwritten. A dry run also lists the assets that are
    fetched only by name, without counting them as missing.
    """
    failures = 0
    for name in ASSETS if dry_run else names:
        asset = ASSETS[name]
        path = directory / name
        if path.exists():
            if asset_digest(asset, path) == asset.sha256:
                print(f"ok       {name}")
            else:
                print(
                    f"MISMATCH {name}: contents differ from the digest in {Path(__file__).name}; "
                    f"move the file away and rerun to fetch it again"
                )
                failures += 1
            continue
        if name not in names:
            print(
                f"BY NAME  {name}: `fetch_assets.py {name}` fetches {source_of(name, asset)} "
                f"({asset.used_by})"
            )
            continue
        if dry_run:
            print(f"MISSING  {name}: would fetch {source_of(name, asset)} ({asset.used_by})")
            failures += 1
            continue
        try:
            fetch(name, asset, directory)
            print(f"ok       {name}")
        except DownloadError as error:
            print(f"FAILED   {error}. Place {name} at {path} by hand.")
            failures += 1
    return 1 if failures else 0


def main() -> int:
    """Parse the command line, verify and fetch the assets, and return the process exit code."""
    optional = sorted(set(ASSETS) - set(DEFAULT))
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "extra",
        nargs="*",
        metavar="NAME",
        help=f"also fetch these files ({', '.join(optional)}); the default "
        f"files are always handled",
    )
    parser.add_argument(
        "--assets-dir",
        type=Path,
        default=None,
        help="directory of the assets (default: ALPHAWISE_ASSETS, then <repo>/assets)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="verify what is on disk and list what would be fetched, download nothing",
    )
    args = parser.parse_args()
    unknown = sorted(set(args.extra) - set(ASSETS))
    if unknown:
        parser.error(f"unknown asset {', '.join(unknown)}; choose from {', '.join(ASSETS)}")
    names = list(DEFAULT) + [name for name in optional if name in args.extra]
    return run(args.assets_dir or assets_dir(), names, args.dry_run)


if __name__ == "__main__":
    run_command(main)
