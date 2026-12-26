"""AlphaWiSE: adaptive weight interpolation for continual multimodal representation learning."""

from importlib import metadata

try:
    __version__ = metadata.version("alphawise")
except metadata.PackageNotFoundError:  # a checkout that was never installed
    __version__ = "unknown"
