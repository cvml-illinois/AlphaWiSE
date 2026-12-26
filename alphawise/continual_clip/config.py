"""Flat configuration of the class-incremental benchmarks.

Each benchmark package declares one flat dict of defaults. :func:`load_flat_config` overlays
it with YAML files and then with ``--set key=value`` overrides, and every layer may only name
a key the defaults declare, so a misspelled key raises an error. A run is one process on one
device, so a flat document keeps the whole configuration visible in one place and serializes
as-is into the run's ``config.json``.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from ..config import read_config_file, read_set_value
from ..utils.checks import KeyStop, ValueStop, check_file


def load_flat_config(
    defaults: Mapping[str, Any],
    *yaml_paths: str | Path | None,
    overrides: Mapping[str, Any] | None = None,
) -> dict:
    """Return ``defaults`` overlaid with each YAML file and then with the overrides. Later layers
    take precedence."""
    cfg = copy.deepcopy(dict(defaults))
    for path in yaml_paths:
        if path:
            file = check_file(
                path,
                "the config file",
                "Give the path of a config file that "
                "exists. A relative path is read from the directory that the "
                "command runs in.",
            )
            _update(cfg, read_config_file(file), source=str(path))
    _update(cfg, overrides or {}, source="--set")
    return cfg


def _update(cfg: dict, values: Mapping[str, Any], *, source: str) -> None:
    unknown = sorted(set(values) - set(cfg), key=str)
    if unknown:
        raise KeyStop(
            f"{source}: unknown keys {unknown}. The keys are {', '.join(sorted(cfg))}. "
            f"Use one of them."
        )
    cfg.update(values)


def parse_overrides(assignments: Iterable[str] | None) -> dict:
    """Parse repeated ``key=value`` strings into a typed override dict (the scalar rules of
    :func:`alphawise.config.read_yaml`, so ``1e-4`` is a number here as in a file)."""
    out: dict[str, Any] = {}
    for item in assignments or []:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueStop(f"expected key=value, got {item!r}")
        out[key.strip()] = read_set_value(key.strip(), value)
    return out


def parse_methods(text: str, allowed: Sequence[str]) -> list[str]:
    """Return the method names of a comma list, each checked against ``allowed``."""
    methods = text.split(",")
    unknown = sorted(set(methods) - set(allowed))
    if unknown:
        raise ValueStop(f"unknown methods {unknown}; choose from {list(allowed)}")
    return methods
