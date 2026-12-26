"""Resolution of the shipped YAML configuration into one interpolated document.

Layers, lowest precedence first:

1. ``configs/base.yaml``, always;
2. the overlay files named by the caller, each expanded through its own ``includes:``;
3. the files named by ``ALPHAWISE_CONFIG`` (os.pathsep separated), the site-local escape
   hatch where an operator keeps absolute data roots that must never ship;
4. ``ALPHAWISE__<DOTTED__KEY>`` environment variables;
5. explicit overrides from the command line.

Layers 4 and 5 may only touch keys that already exist, so a typo fails loudly instead of
being silently ignored. Interpolation runs once at the end, after every layer has been
merged, so overriding a root path propagates into every value derived from it.

A file of layer 2 or 3 takes precedence over the files before it, and so do the files it
includes. When an include resets a key that an earlier file of the caller set, :func:`load`
reports it in one line per key, because the caller named the earlier file and not the include.
"""

from __future__ import annotations

import copy
import os
import re
import shlex
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping

import yaml

from .utils.checks import Stop

REPO_ROOT = Path(__file__).resolve().parents[1]

ENV_PREFIX = "ALPHAWISE__"
CONFIG_DIR_ENV = "ALPHAWISE_CONFIG_DIR"
_REFERENCE = re.compile(r"\$\{([^{}]+)\}")
_MAX_INTERPOLATION_PASSES = 10
_ABSENT = object()
#: The lines about keys reset by an include that this process has already printed. A command
#: may resolve its configuration more than once.
_REPORTED_RESETS: set[str] = set()


class _Loader(yaml.SafeLoader):
    """The YAML reader of every config file, ``--set`` value, and environment value.

    YAML 1.1 reads a number in exponent notation as a float only when it has a dot and a
    signed exponent, so ``1e-4`` and ``1.0e4`` would stay text and surface at the first line
    that computes with them. This reader reads them as numbers, and a quoted ``"1e-4"`` stays
    text.
    """


_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"^[-+]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)[eE][-+]?[0-9]+$"),
    list("-+0123456789."),
)


def read_yaml(text: str | bytes, what: str = "the text", remedy: str = "Correct it.") -> Any:
    """Parse YAML text as every layer of the configuration is parsed (:class:`_Loader`).

    Text that the reader cannot parse raises a :class:`ConfigStop`. ``what`` names the text in
    its message and ``remedy`` says what to do next, as in
    :func:`alphawise.utils.checks.check_file`.
    """
    try:
        return yaml.load(text, Loader=_Loader)
    # Only PyYAML runs inside this call, so whatever it raises is a statement about the text.
    except Exception as error:
        raise ConfigStop(f"{what} is not valid YAML: {_yaml_problem(error)}. {remedy}") from None


def _yaml_problem(error: Exception) -> str:
    """Return what PyYAML reports about a text on one line, with the place when it names one."""
    mark = getattr(error, "problem_mark", None)
    place = f" at line {mark.line + 1}, column {mark.column + 1}" if mark else ""
    problem = str(getattr(error, "problem", None) or error)
    # PyYAML splits its sentence about a second document between two fields, context and problem.
    if problem.startswith("but "):
        problem = f"{getattr(error, 'context')} {problem}"
    return " ".join(f"{problem}{place}".split())


def read_config_file(path: Path) -> dict[str, Any]:
    """Return the mapping that one config file holds, which is empty for an empty file."""
    document = read_yaml(
        path.read_bytes(), f"the config file {path}", "Correct the file at that place."
    )
    if document is None:
        return {}
    if not isinstance(document, dict):
        raise ConfigStop(
            f"the config file {path} holds no mapping at its top level. Write every setting "
            f"as key: value."
        )
    return document


def read_set_value(key: str, value: str) -> Any:
    """Read the value of one ``--set key=value`` as a config file would hold it."""
    return read_yaml(
        value,
        f"the value of --set {key}, {value!r},",
        "Write the value as it would stand in a config file. To pass a text value in "
        "quotes, quote the whole argument for the shell, as in --set 'key=\"text\"'.",
    )


def _read_env_value(name: str, value: str) -> Any:
    """Read the value of one environment variable as a config file would hold it."""
    return read_yaml(
        value, f"the value of the environment variable {name}, {value!r},", "Correct the variable."
    )


class _Dumper(yaml.SafeDumper):
    """The YAML writer that pairs with :class:`_Loader`.

    A text is written in double quotes when it holds a line break or when the reader would not
    return its plain form unchanged, so ``"1e-4"``, ``"true"``, and a text with a line break
    come back as the text they were. PyYAML chooses the style of every other text.
    """


def _represent_text(dumper: yaml.SafeDumper, text: str) -> yaml.ScalarNode:
    plain = len(text.splitlines()) < 2 and _reads_as_itself(text)
    return dumper.represent_scalar("tag:yaml.org,2002:str", text, style=None if plain else '"')


_Dumper.add_representer(str, _represent_text)


def _reads_as_itself(text: str) -> bool:
    try:
        return bool(read_yaml(text) == text)
    except ConfigStop:
        return False


class ConfigError(Exception):
    """The program reads a key that no config file declares. That is a defect of the program
    and keeps its traceback. :class:`ConfigStop` is the error that a user's file, option, or
    environment causes."""


class ConfigStop(Stop, ConfigError):
    """A config file is missing, a key is unknown, a reference cannot be resolved, or a text is
    not valid YAML."""


class Config:
    """A resolved document, addressed by dotted key: ``cfg["train.optimizer.lr"]``."""

    def __init__(self, data: dict[str, Any]):
        self._data = data

    def __getitem__(self, dotted: str) -> Any:
        return _lookup(self._data, dotted)

    def __contains__(self, dotted: str) -> bool:
        try:
            _lookup(self._data, dotted)
        except ConfigError:
            return False
        return True

    def get(self, dotted: str, default: Any = None) -> Any:
        return self[dotted] if dotted in self else default

    def to_dict(self) -> dict[str, Any]:
        """Return a deep copy of the resolved document, so a caller may mutate it freely."""
        return copy.deepcopy(self._data)

    def dump(self, path: str | Path) -> None:
        """Write the resolved document as YAML, keys in their declared order.

        Every ``${...}`` reference has already been expanded, so the file records the values
        a run actually used rather than the environment it was resolved against.
        """
        Path(path).write_text(yaml.dump(self._data, Dumper=_Dumper, sort_keys=False))


def load(
    *overlays: str | Path,
    cli_overrides: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
    appended: int = 0,
) -> Config:
    """Merge every layer over ``base.yaml`` and interpolate once, giving a resolved document.

    Each overlay is a path, or a bare name resolved under :func:`config_dir`, and later
    overlays take precedence over earlier ones. ``env`` defaults to ``os.environ`` and serves
    both the environment layers described above and the ``${env:...}`` references expanded at
    the end, so a caller can resolve a document against a synthetic environment.

    The last ``appended`` overlays are files that the command adds after those its user
    named, as the trainer adds the file of ``--method``. A key that an earlier overlay set and
    that such a file, or a file that a later overlay includes, resets is reported in one
    printed line, unless a later layer restores the value.
    """
    env = os.environ if env is None else env
    document = _read(config_dir() / "base.yaml", set())
    files = [*overlays, *filter(None, env.get("ALPHAWISE_CONFIG", "").split(os.pathsep))]
    resets = _merge_files(document, files, range(len(overlays) - appended, len(overlays)))
    for name, value in env.items():
        if name.startswith(ENV_PREFIX):
            key = name[len(ENV_PREFIX) :].lower().replace("__", ".")
            _assign(document, key, _read_env_value(name, value))
    for dotted, value in (cli_overrides or {}).items():
        _assign(document, dotted, value)
    resolved = _interpolate(document, env)
    _report_resets(resets, resolved, env)
    return Config(resolved)


def _merge_files(
    document: dict[str, Any], files: Iterable[str | Path], appended: range
) -> dict[str, tuple[str | Path, Any, str | Path, str, bool]]:
    """Merge the caller's files into ``document`` in order and return the keys that were reset.

    The result is ``{key: (file that set it, its value, later file, how, named)}``, where
    ``named`` says that the user named the later file, so that giving the first file after
    it is a way to keep the key.

    A key belongs to the caller once the text of one of these files itself, not of a file it
    includes, sets the key. The key is reset when a file that a later one includes changes it
    and the later file's own text does not set it again, or when a file at one of the
    positions ``appended``, which the command and not its user added, sets it to another value.
    """
    owned: dict[str, tuple[str | Path, Any]] = {}
    resets: dict[str, tuple[str | Path, Any, str | Path, str, bool]] = {}
    for position, name in enumerate(files):
        included, own = _read_parts(name, set())
        by_command = position in appended
        before = {key: _peek(document, key) for key in owned}
        _merge(document, _merge(included, own))
        for key, old in before.items():
            changed = _peek(document, key) != old
            if _sets(own, key) and not by_command:
                # The caller named this file after the other, so its own text decides the key.
                resets.pop(key, None)
            elif changed:
                how = "and sets" if _sets(own, key) else "and a file it includes sets"
                resets[key] = (*owned[key], name, how, position < appended.start)
        if not by_command:
            for key in [key for key in owned if _sets(own, key)]:
                del owned[key]
            owned.update({key: (name, value) for key, value in _leaves(own)})
    return resets


def _report_resets(
    resets: Mapping[str, tuple[str | Path, Any, str | Path, str, bool]],
    resolved: dict[str, Any],
    env: Mapping[str, str],
) -> None:
    """Print one line per key of ``resets`` whose resolved value is not the one its file set."""
    if env.get("RANK", "0") != "0":  # under torchrun every rank resolves the configuration
        return
    for key, (file, value, later, how, named) in resets.items():
        try:
            wanted = _interpolate(value, env, resolved)
        except ConfigError:
            wanted = value
        final = _peek(resolved, key)
        if final == wanted:
            continue
        line = (
            f"note: {key} is {_as_yaml(final)}, not the {_as_yaml(wanted)} of {file}: "
            f"{later} is read after it {how} the key again. To keep the value, pass "
            f"--set {shlex.quote(f'{key}={_as_yaml(wanted)}')}"
            + (f", or give {file} after {later}." if named else ".")
        )
        if line not in _REPORTED_RESETS:
            _REPORTED_RESETS.add(line)
            print(line, flush=True)


def _as_yaml(value: Any) -> str:
    """Return a value on one line as it is written after ``--set key=``, in the form that the
    reader returns as the same value."""
    if value is _ABSENT:
        return "<absent>"
    written = yaml.dump(
        value,
        Dumper=_Dumper,
        default_flow_style=True,
        sort_keys=False,
        allow_unicode=True,
        width=sys.maxsize,
    )
    # PyYAML ends a plain scalar that is a whole document with the document end marker.
    return written.removesuffix("\n").removesuffix("\n...")


def _leaves(node: Mapping[str, Any], prefix: str = "") -> Iterator[tuple[str, Any]]:
    """Yield ``(dotted key, value)`` for every value of a document that is not a section."""
    for key, value in node.items():
        dotted = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping) and value:
            yield from _leaves(value, dotted)
        else:
            yield dotted, value


def _sets(document: Mapping[str, Any], dotted: str) -> bool:
    """Return whether the text of one file decides the value at ``dotted``. It does when it
    contains the key, or when it replaces a section above the key by a value."""
    node: Any = document
    for key in dotted.split("."):
        if not isinstance(node, Mapping):
            return True
        if key not in node:
            return False
        node = node[key]
    return True


def _peek(document: Mapping[str, Any], dotted: str) -> Any:
    """Return the value at ``dotted``, or :data:`_ABSENT` when the document has no such key."""
    try:
        return _lookup(document, dotted)
    except ConfigError:
        return _ABSENT


def overrides_from_cli(assignments: Iterable[str]) -> dict[str, Any]:
    """Parse repeated ``--set dotted.key=value`` flags into a mapping for :func:`load`."""
    overrides = {}
    for assignment in assignments:
        dotted, separator, value = assignment.partition("=")
        if not separator:
            raise ConfigStop(f"expected dotted.key=value, got {assignment!r}")
        overrides[dotted.strip()] = read_set_value(dotted.strip(), value)
    return overrides


def config_dir() -> Path:
    """Return the directory of the shipped configs.

    The directory is resolved at call time rather than at import, because the configs are
    repository data and are not installed into the package. After ``pip install`` the
    repository-relative default does not exist, so an installed copy must be told where they
    are through the environment variable ``ALPHAWISE_CONFIG_DIR``.
    """
    override = os.environ.get(CONFIG_DIR_ENV)
    return Path(override).expanduser() if override else REPO_ROOT / "configs"


def _read(name: str | Path, seen: set[Path], base: Path | None = None) -> dict[str, Any]:
    """Read one config file and expand its ``includes:`` depth first.

    An overlay named by the caller is tried as given, then under :func:`config_dir`. An
    include is tried relative to the including file (``base``), then under
    :func:`config_dir`, and never against the working directory, so experiment configs
    outside ``configs/`` can include their neighbors and the shipped configs alike, and a
    file of the same name in the working directory cannot shadow either.
    """
    included, own = _read_parts(name, seen, base)
    return _merge(included, own)


def _read_parts(
    name: str | Path, seen: set[Path], base: Path | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return one config file in two parts: what the files it includes give, merged depth first,
    and its own text. :func:`_read` returns the second merged over the first."""
    path = first = Path(name) if base is None else base / name
    if not path.is_file():
        path = config_dir() / name
    if not path.is_file():
        message = (
            f"no such config file: {name}, looked for at {first} and under "
            f"{config_dir()}, the configs folder that {CONFIG_DIR_ENV} overrides."
        )
        beside = sorted(entry.name for entry in path.parent.glob("*.yaml"))
        if beside:
            message += f" The files in {path.parent} are {', '.join(beside)}."
        raise ConfigStop(
            message
            + (
                " Drop the leading configs/, since a name is read under the configs folder."
                if str(name).startswith("configs/")
                else " Name a file that exists."
            )
        )
    path = path.resolve()
    if path in seen:
        return {}, {}
    seen.add(path)
    document = read_config_file(path)
    included: dict[str, Any] = {}
    for include in _included_names(document, path):
        _merge(included, _read(include, seen, base=path.parent))
    return included, document


def _included_names(document: dict[str, Any], path: Path) -> list[str]:
    """Take the ``includes`` entry out of one config file and return the file names it lists,
    none when the entry is absent or empty."""
    names = document.pop("includes", None)
    if names is None:
        return []
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise ConfigStop(
            f"the includes entry of the config file {path} is {_as_yaml(names)}, not a list of file "
            f"names. Write it as includes: [first.yaml, second.yaml]."
        )
    return names


def _merge(base: dict[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    """Merge ``overlay`` into ``base`` by key, recursing into sections. A scalar or a list
    replaces the old value as a whole, since a list is a value."""
    for key, value in overlay.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def _assign(document: dict[str, Any], dotted: str, value: Any) -> None:
    """Override one leaf, refusing keys that no config file declares.

    A section marked ``__open__: true`` is a registry rather than a schema, so new keys
    may be created anywhere below it.
    """
    *sections, leaf = dotted.split(".")
    node = document
    is_open = bool(node.get("__open__"))
    for index, section in enumerate(sections):
        child = node.get(section)
        if not isinstance(child, dict):
            if not is_open:
                raise ConfigStop(
                    f"unknown config key {dotted!r}: {section!r} is not a section. The keys "
                    f"under {'.'.join(sections[:index]) or 'the top level'} are "
                    f"{', '.join(sorted(map(str, node)))}. Start the key with one of them."
                )
            child = node[section] = {}
        node = child
        is_open = is_open or bool(node.get("__open__"))
    if leaf not in node and not is_open:
        raise ConfigStop(
            f"unknown config key {dotted!r}. The keys under "
            f"{'.'.join(sections) or 'the top level'} are {', '.join(sorted(map(str, node)))}. "
            f"Use one of them."
        )
    node[leaf] = value


def _lookup(document: Mapping[str, Any], dotted: str) -> Any:
    node: Any = document
    for key in dotted.split("."):
        if not isinstance(node, Mapping) or key not in node:
            raise ConfigError(f"unknown config key {dotted!r}")
        node = node[key]
    return node


def _interpolate(
    node: Any, env: Mapping[str, str], document: Mapping[str, Any] | None = None
) -> Any:
    """Expand the references of ``node`` against ``document``, or against ``node`` itself
    when it is the whole document."""
    # References may nest inside the default of another reference, so expand repeatedly
    # until a pass changes nothing.
    for _ in range(_MAX_INTERPOLATION_PASSES):
        source = node if document is None else document
        expanded = _map_strings(node, lambda text: _expand(text, source, env))
        if expanded == node:
            return expanded
        node = expanded
    raise ConfigStop("interpolation did not settle; check for a cycle in ${...} references")


def _map_strings(node: Any, expand: Callable[[str], Any]) -> Any:
    if isinstance(node, dict):
        return {key: _map_strings(value, expand) for key, value in node.items()}
    if isinstance(node, list):
        return [_map_strings(value, expand) for value in node]
    return expand(node) if isinstance(node, str) else node


def _expand(text: str, document: Mapping[str, Any], env: Mapping[str, str]) -> Any:
    whole = _REFERENCE.fullmatch(text)
    if whole:
        return _resolve(whole.group(1), document, env)
    return _REFERENCE.sub(lambda m: str(_resolve(m.group(1), document, env)), text)


def _resolve(reference: str, document: Mapping[str, Any], env: Mapping[str, str]) -> Any:
    if reference == "repo_root":
        return str(REPO_ROOT)
    if reference.startswith("env:"):
        name, separator, default = reference[len("env:") :].partition(":-")
        if name in env:
            return _read_env_value(name, env[name])
        if not separator:
            raise ConfigStop(f"environment variable {name} is required but not set")
        return read_yaml(
            default,
            f"the default of the reference ${{{reference}}}, {default!r},",
            "Correct it in the config file that holds the reference.",
        )
    try:
        return _lookup(document, reference)
    except ConfigError:
        raise ConfigStop(
            f"the reference ${{{reference}}} names a key that no config file declares. "
            "Correct it in the config file that holds the reference."
        ) from None
