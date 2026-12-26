"""Properties of the configuration layers (:mod:`alphawise.config`) on generated documents.

Most documents are generated flat, as one value per path of keys, and written as sections. The
expected result of several layers is then the last value given to each path, computed without the
merge.
"""

import contextlib
import copy
import io
import json
import os
import shlex
import string

import pytest
import yaml

from alphawise.config import (
    CONFIG_DIR_ENV,
    ENV_PREFIX,
    Config,
    ConfigStop,
    _as_yaml,
    _interpolate,
    _merge,
    load,
    overrides_from_cli,
    read_yaml,
)
from alphawise.continual_clip.config import load_flat_config, parse_overrides
from alphawise.utils.checks import Stop
from support import repository_stand_in

pytest.importorskip("hypothesis")

from hypothesis import example, given  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

SECTIONS = st.sampled_from(["data", "train", "fusion"])
LEAVES = st.sampled_from(["lr", "root", "batch_size"])
#: The name of a section is never the name of a value, so any set of paths has one schema.
PATHS = st.builds(lambda above, leaf: (*above, leaf), st.lists(SECTIONS, max_size=2), LEAVES)

FLOATS = st.floats(allow_nan=False, allow_infinity=False)
NUMBERS = st.integers() | FLOATS
NOT_TEXT = st.none() | st.booleans() | NUMBERS
#: Text that YAML reads as the same text when it is written without quotes.
FOLDERS = st.text(string.ascii_lowercase, min_size=1, max_size=4).map("./{}".format)
VALUES = NOT_TEXT | FOLDERS | st.lists(NOT_TEXT | FOLDERS, max_size=3)
FLAT = st.dictionaries(PATHS, VALUES, max_size=5)

#: Any text without a reference, often with a blank at its start or end.
TEXT = st.text(" ab", max_size=4) | st.text(max_size=6).filter(lambda text: "${" not in text)
#: Documents in which one key may be a section in one file and a value in another. No section is
#: empty.
ANY_DOCUMENT = st.dictionaries(
    SECTIONS,
    st.recursive(
        NOT_TEXT | TEXT | st.lists(NUMBERS | TEXT, max_size=2),
        lambda below: st.dictionaries(SECTIONS, below, min_size=1, max_size=3),
        max_leaves=6,
    ),
)


def values_for(paths):
    """Return a strategy for flat documents that give a value to some of ``paths``."""
    return st.fixed_dictionaries({}, optional=dict.fromkeys(paths, VALUES))


def layers(number):
    """Return a strategy for ``number`` flat documents over a few paths that they share, so that one
    often replaces a value of another."""
    shared = st.lists(PATHS, min_size=1, max_size=4, unique=True)
    return shared.flatmap(
        lambda paths: st.lists(values_for(paths), min_size=number, max_size=number)
    )


def stairs(number):
    """Return ``number`` flat documents, where document k gives the value k to every path from the
    k-th on. As long as there are at least as many paths as documents, the last document that gives
    path k is document k, and any two documents merged in the other order change a value."""
    paths = [(section, leaf) for section in ("data", "train", "fusion") for leaf in ("lr", "root")]
    paths = [("root",), *paths][:number]
    return [dict.fromkeys(paths[step:], step) for step in range(number)]


def nested(flat):
    """Return the document of sections that holds every value of ``flat`` at its path."""
    document = {}
    for path, value in flat.items():
        node = document
        for key in path[:-1]:
            node = node.setdefault(key, {})
        node[path[-1]] = value
    return document


def flattened(document, above=()):
    """Return the value at every path of a document, the inverse of :func:`nested`."""
    flat = {}
    for key, value in document.items():
        path = (*above, key)
        flat.update(flattened(value, path) if isinstance(value, dict) else {path: value})
    return flat


def overlap(path, other):
    """Return whether two paths are equal or one of them begins with the other."""
    return all(key == other_key for key, other_key in zip(path, other))


def merged(*layers):
    """Merge the layers in order, each from a copy, so that the merge changes none of them."""
    result = {}
    for layer in layers:
        _merge(result, copy.deepcopy(layer))
    return result


def as_typed(value):
    """Return a value as a person writes it after ``--set key=`` or in an environment variable."""
    return value if isinstance(value, str) else json.dumps(value)


def as_options(flat):
    return [f"{'.'.join(path)}={as_typed(value)}" for path, value in flat.items()]


def as_variables(flat):
    return {ENV_PREFIX + "__".join(path).upper(): as_typed(value) for path, value in flat.items()}


def load_from(folder, base, *overlays, site=(), variables=None, options=()):
    """Write ``base`` and the other files into ``folder`` and resolve them through :func:`load`, as
    a command does."""

    def write(name, flat):
        path = folder / f"{name}.yaml"
        path.write_text(yaml.safe_dump(nested(flat)))
        return str(path)

    write("base", base)
    os.environ[CONFIG_DIR_ENV] = str(folder)
    named = [write(f"overlay_{i}", flat) for i, flat in enumerate(overlays)]
    site_files = [write(f"site_{i}", flat) for i, flat in enumerate(site)]
    env = {**(variables or {}), "ALPHAWISE_CONFIG": os.pathsep.join(site_files)}
    return load(*named, env=env, cli_overrides=overrides_from_cli(options)).to_dict()


@example({"data": {"train": 1, "fusion": 2}}, {"data": {"fusion": None}})
@given(ANY_DOCUMENT, ANY_DOCUMENT)
def test_an_overlay_sets_its_values_and_keeps_the_rest(base, overlay):
    """An overlay sets the values it gives and leaves every other value of the layer below as it
    was, except where one of its values replaces a whole section or one of its sections replaces a
    value. An empty overlay or the same overlay a second time changes nothing."""
    given_overlay = copy.deepcopy(overlay)
    result = _merge(copy.deepcopy(base), overlay)
    assert overlay == given_overlay
    changed = flattened(overlay)
    kept = {
        path: value
        for path, value in flattened(base).items()
        if not any(overlap(path, other) for other in changed)
    }
    assert flattened(result) == {**kept, **changed}
    assert merged(base, overlay, overlay) == result
    assert merged(base, {}) == base


@example([{("lr",): 1}, {("lr",): None}, {}])
@example(stairs(3))
@given(layers(3))
def test_the_last_layer_that_gives_a_value_wins(files):
    """Of several files that share keys, each value is the one of the last file that gives it, in
    whatever groups the files are merged."""
    last_wins = {}
    for flat in files:
        last_wins.update(flat)
    first, second, third = map(nested, files)
    assert merged(first, second, third) == nested(last_wins)
    assert merged(first, merged(second, third)) == nested(last_wins)


@example(stairs(7))
@given(layers(7))
def test_layers_take_precedence_in_the_documented_order(flats):
    """A value comes from the highest layer that gives it: --set, then an environment variable, then
    the files of ALPHAWISE_CONFIG, then the files of the command, then base.yaml."""
    base, *overlays = flats[:3]
    site = flats[3:5]
    expected = {}
    for flat in flats[:5]:
        expected.update(flat)
    # A variable and an option may set only a key that a file declares.
    variables, options = (
        {path: value for path, value in flat.items() if path in expected} for flat in flats[5:]
    )
    expected.update(variables)
    expected.update(options)
    with repository_stand_in() as folder:
        resolved = load_from(
            folder,
            base,
            *overlays,
            site=site,
            variables=as_variables(variables),
            options=as_options(options),
        )
    assert resolved == nested(expected)


@st.composite
def undeclared_keys(draw):
    """Draw a base document and the path of a key that it does not declare, which stands beside the
    declared keys, in a section of its own, or below a value."""
    base = draw(FLAT.filter(bool))
    below = st.builds(lambda path, leaf: (*path, leaf), st.sampled_from(sorted(base)), LEAVES)
    return base, draw(PATHS.filter(lambda path: path not in base) | below)


def set_one(folder, base, path, value, by_variable):
    if by_variable:
        return load_from(folder, base, variables=as_variables({path: value}))
    return load_from(folder, base, options=as_options({path: value}))


@given(undeclared_keys(), VALUES, st.booleans())
def test_a_key_that_no_file_declares_stops(case, value, by_variable):
    """A mistyped key after --set or in an environment variable stops the command, so the setting is
    never ignored in silence."""
    base, path = case
    with repository_stand_in() as folder, pytest.raises(ConfigStop, match="unknown config key"):
        set_one(folder, base, path, value, by_variable)


@given(undeclared_keys(), VALUES, st.booleans(), st.data())
def test_an_open_section_takes_new_keys(case, value, by_variable, data):
    """Below a section marked as open, such as the checkpoint registry, a new key is set without an
    edit of a config file, at any depth."""
    base, path = case
    sections = [path[:depth] for depth in range(len(path)) if path[:depth] not in base]
    marked = data.draw(st.sampled_from(sections))
    with repository_stand_in() as folder:
        resolved = set_one(folder, {**base, (*marked, "__open__"): True}, path, value, by_variable)
    assert flattened(resolved)[path] == value


@st.composite
def derived_documents(draw):
    """Draw the path of a root and, for every other path, the pieces of its value. A piece is a text
    or the path of an earlier value, and a value is one path alone or begins with a text."""
    root, *others = draw(st.lists(PATHS, min_size=2, max_size=4, unique=True))
    earlier, recipe = [root], {}
    for path in others:
        reference = st.sampled_from(earlier)
        text_first = st.tuples(FOLDERS, reference | FOLDERS, reference | FOLDERS)
        recipe[path] = draw(st.tuples(reference) | text_first)
        earlier.append(path)
    return root, recipe


def as_references(root, recipe, form):
    """Return the flat document of a recipe, with a ``${...}`` reference for each piece that is a
    path."""
    flat = {root: "./root"}
    for path, pieces in recipe.items():
        flat[path] = "".join(
            piece if isinstance(piece, str) else form.format(".".join(piece)) for piece in pieces
        )
    return flat


def substituted(root, value, recipe):
    """Return the flat document of a recipe with every reference replaced, once the root is
    ``value``."""
    flat = {root: value}
    for path, pieces in recipe.items():
        values = [piece if isinstance(piece, str) else flat[piece] for piece in pieces]
        # A value that is one reference and nothing else keeps the type of what it refers to.
        flat[path] = values[0] if len(values) == 1 else "".join(map(str, values))
    return flat


@given(
    derived_documents(),
    st.integers() | FOLDERS,
    st.sampled_from(["${{{}}}", "${{env:NOT_SET:-${{{}}}}}"]),
)
def test_an_override_of_a_root_reaches_every_value_derived_from_it(case, value, form):
    """After --set of one root folder, every value derived from it uses the new value, also through
    several references, and no reference is left in the resolved document."""
    root, recipe = case
    with repository_stand_in() as folder:
        resolved = load_from(
            folder, as_references(root, recipe, form), options=as_options({root: value})
        )
    assert resolved == nested(substituted(root, value, recipe))
    assert _interpolate(resolved, {}) == resolved


@example({"data": " a "})
@given(ANY_DOCUMENT)
def test_a_document_without_references_is_unchanged(document):
    """A config file that uses no reference resolves to the values it holds."""
    assert _interpolate(copy.deepcopy(document), {}) == document


COLLECTIONS = st.recursive(
    NOT_TEXT,
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(LEAVES, inner, max_size=3),
    max_leaves=6,
)


@given(st.tuples(st.none() | st.booleans(), st.integers(), FLOATS, COLLECTIONS))
def test_a_printed_value_reads_back_after_set(values):
    """A number, a truth value, a null, or a list or mapping of them is read back with its type from
    the form that the note on a reset key writes after ``--set key=``."""
    read = [overrides_from_cli([f"key={_as_yaml(value)}"])["key"] for value in values]
    # Unlike ==, the written form tells 1, 1.0, and True apart.
    assert repr(read) == repr(list(values))


#: Text that YAML may read as something else when it stands without quotes, and any other text.
#: None of it holds a reference.
TYPED_TEXT = (
    st.sampled_from(["1e-4", "true", "null", "010", "12:30", "2026-02-30"])
    | st.text("ab01.~ \n\t-?:,[]{}#&*!|>'\"%@`", max_size=6)
    | TEXT
)
TYPED_VALUES = NOT_TEXT | TYPED_TEXT | st.lists(NOT_TEXT | TYPED_TEXT, max_size=3)


@example({"data": {"root": "1e-4"}})
@given(st.dictionaries(PATHS, TYPED_VALUES, max_size=5).map(nested))
def test_a_saved_configuration_reads_back(document):
    """The file that :meth:`Config.dump` writes for a resolved configuration gives the same values
    when it is read again, also for a text that looks like a number or a truth value."""
    with repository_stand_in() as folder:
        path = folder / "config.yaml"
        Config(document).dump(path)
        assert repr(read_yaml(path.read_text())) == repr(document)


# A value wider than 80 columns, the width at which PyYAML breaks a line by default.
@example(("root",), (["./folder"] * 10, None))
@given(PATHS, st.tuples(TYPED_VALUES, TYPED_VALUES).filter(lambda pair: pair[0] != pair[1]))
def test_the_option_of_the_note_restores_the_value(path, pair):
    """When a file that a later one includes resets a value of the user, the printed note is one
    line, and the --set option in it, pasted into a shell, restores the value."""
    value, shipped = pair
    with repository_stand_in() as folder:
        os.environ[CONFIG_DIR_ENV] = str(folder)
        for name, own in (("base", shipped), ("mine", value), ("shipped", shipped)):
            # With every text in quotes and every other value tagged with its type, the file holds
            # exactly the generated value.
            text = yaml.safe_dump(nested({path: own}), default_style='"')
            (folder / f"{name}.yaml").write_text(text)
        (folder / "later.yaml").write_text("includes: [shipped.yaml]\n")
        files = [str(folder / "mine.yaml"), str(folder / "later.yaml")]

        def resolve(*options):
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                resolved = load(*files, env={}, cli_overrides=overrides_from_cli(options))
            return flattened(resolved.to_dict())[path], printed.getvalue()

        note = resolve()[1]
        assert note.count("\n") == 1
        command = note.rpartition("To keep the value, pass ")[2].rpartition(", or give ")[0]
        flag, option = shlex.split(command)
        assert flag == "--set"
        restored, second_note = resolve(option)
    assert repr(restored) == repr(value)
    assert second_note == ""


#: The keys of a file, where a person also writes a number or a null in place of a name.
KEYS = st.none() | st.integers() | st.sampled_from(["train", "lr", "root"])
TYPED_FILES = TYPED_TEXT | st.dictionaries(
    KEYS, NUMBERS | st.dictionaries(KEYS, NUMBERS, max_size=2), max_size=3
).map(yaml.safe_dump)


# No February has 30 days. PyYAML raises a ValueError for such a date and no error of its own.
@example("2026-02-30", "train.lr")
@example("1: 2\na: 3", "trian.lr")
@example("train: {1: 2}", "train.lrr")
@given(TYPED_FILES, st.sampled_from(["train.lr", "train.lrr", "trian.lr"]))
def test_malformed_text_ends_in_a_stop(text, key):
    """Whatever a person types after --set, in an environment variable, or in a config file, also
    beside a mistyped key, the command reads it or stops."""
    variable = ENV_PREFIX + key.upper().replace(".", "__")
    with repository_stand_in() as folder:
        os.environ[CONFIG_DIR_ENV] = str(folder)
        (folder / "base.yaml").write_text("train: {lr: 1}\n")
        typed = folder / "typed.yaml"
        typed.write_text(text, encoding="utf-8")
        for read in (
            lambda: overrides_from_cli([f"{key}={text}"]),
            lambda: parse_overrides([f"{key}={text}"]),
            lambda: load(env={variable: text}),
            lambda: load(str(typed), env={variable: "2"}),
            lambda: load(str(typed), env={}, cli_overrides={key: 2}),
            lambda: load_flat_config({"lr": 1}, typed),
        ):
            with contextlib.suppress(Stop):
                read()
