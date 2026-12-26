"""Properties of the rules that turn a corpus into phases, exemplars, and batches, on generated
inputs. The rules cover the phases of a class order, the exemplar memory, the draw of the current
phase, the clip id in a file name, the lists and tables read from disk, the tasks of the
class-incremental benchmarks, and the batch of one rank.

A count or an order that a test expects is computed from the generated input, and the size of the
paper's corpus appears nowhere. The tests in tests/paper hold those numbers.
"""

import csv
import io
import itertools
import random
import string
import tempfile
from collections import Counter
from pathlib import Path

import pytest

from alphawise.continual_cls.datasets import seen_classes, task_classes
from alphawise.data.audioset import (
    CLASS_ORDERS,
    build_exemplars,
    phase_label_ids,
    read_clip_list,
)
from alphawise.data.clip_files import (
    YT_ID_LENGTH,
    build_wav_lookup,
    extract_yt_id,
    read_label_csv,
    wav_clip_id,
)
from alphawise.data.fusion_memory import draw_current_phase
from alphawise.utils.checks import ValueStop
from alphawise.utils.dist import split_batch

pytest.importorskip("hypothesis")

from hypothesis import example, given  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

ID_CHARACTERS = string.ascii_letters + string.digits + "_-"
#: Clip ids. The characters that a wrong reading would take for a prefix or a separator come first
#: more often than by chance.
CLIP_IDS = st.builds(
    lambda first, rest: first + rest,
    st.sampled_from("Y_-") | st.sampled_from(ID_CHARACTERS),
    st.text(ID_CHARACTERS, min_size=YT_ID_LENGTH - 1, max_size=YT_ID_LENGTH - 1),
)
#: The start or the end of a segment, as it is written in a file name or a table.
SECONDS = st.from_regex(r"[0-9]{1,5}|[0-9]{1,5}\.[0-9]{1,3}", fullmatch=True)
LABELS = st.text(string.ascii_lowercase + string.digits + "_", min_size=1, max_size=4).map(
    "/m/{}".format
)
LABEL_LISTS = st.lists(LABELS, unique=True, max_size=12)
PADDING = st.text(" \t", max_size=2)


def written(folder, text):
    """Write ``text`` to a file in ``folder`` byte for byte and return the path of the file."""
    path = Path(folder) / "listing.txt"
    with open(path, "w", newline="") as handle:
        handle.write(text)
    return path


@given(LABEL_LISTS, st.integers(1, 14))
def test_phases_partition_the_classes_in_order(labels, size):
    """Every phase holds the configured number of classes, no class is in two phases, and the phases
    follow the order of the ontology. The last classes that fill no phase are left out."""
    phases = phase_label_ids(labels, classes_per_phase=size)
    count, left_over = divmod(len(labels), size)
    assert [len(phase) for phase in phases] == [size] * count
    placed = [label for phase in phases for label in phase]
    assert placed == labels[: len(labels) - left_over]


@given(LABEL_LISTS, st.integers(1, 14))
def test_reverse_order_reads_the_same_phases_backwards(labels, size):
    """A reverse run trains on the phases of the forward run, last to first. The reversed class list
    gives every phase the same classes exactly when no class is left over or no phase exists."""
    forward, reverse = (
        phase_label_ids(labels, class_order=order, classes_per_phase=size) for order in CLASS_ORDERS
    )
    assert reverse == forward[::-1]
    of_reversed_list = phase_label_ids(labels[::-1], classes_per_phase=size)
    same_sets = list(map(set, reverse)) == list(map(set, of_reversed_list))
    assert same_sets == (len(labels) % size == 0 or not forward)


@st.composite
def phase_files(draw):
    """Draw an ontology, a list of phases of any sizes over some of its classes, and the lines of
    the file that lists them."""
    ontology = draw(st.lists(LABELS, unique=True, min_size=1, max_size=12))
    placed = draw(st.permutations(ontology))[: draw(st.integers(1, len(ontology)))]
    cuts = sorted(draw(st.sets(st.integers(1, len(placed)), max_size=3)) | {0, len(placed)})
    phases = [placed[start:end] for start, end in zip(cuts, cuts[1:])]
    blank = st.text(" \t", min_size=1, max_size=2)
    lines = [draw(PADDING) + draw(blank).join(phase) + draw(PADDING) for phase in phases]
    return ontology, phases, lines


@given(phase_files())
def test_a_phase_file_is_read_as_written(case):
    """A file that names the classes of each phase gives exactly those phases, in the order of its
    lines or, for a reverse run, from the last line to the first."""
    ontology, phases, lines = case
    with tempfile.TemporaryDirectory() as folder:
        path = written(folder, "\n".join(lines) + "\n")
        forward, reverse = (
            phase_label_ids(ontology, class_order=order, phase_classes=path)
            for order in CLASS_ORDERS
        )
    assert forward == phases
    assert reverse == phases[::-1]


@given(phase_files(), st.data())
def test_a_phase_file_with_a_mistake_stops(case, data):
    """A phase file with a class listed twice, an empty line, or a class that the ontology lacks
    stops the run, so no phase is trained on the wrong classes."""
    ontology, phases, lines = case
    position = data.draw(st.integers(0, len(lines)))
    repeated = data.draw(st.sampled_from([label for phase in phases for label in phase]))
    files = [
        [*lines[:position], mistake, *lines[position:]]
        for mistake in (repeated, data.draw(PADDING), "/t/unknown")
    ]
    files.append([f"{lines[0]} {phases[0][0]}", *lines[1:]])
    for mistaken in files:
        with tempfile.TemporaryDirectory() as folder, pytest.raises(ValueError):
            phase_label_ids(ontology, phase_classes=written(folder, "\n".join(mistaken) + "\n"))


@given(st.integers(1, 12), st.integers(1, 9), st.integers(0, 2**32 - 1), st.data())
def test_tasks_split_the_classes_evenly(tasks, size, seed, data):
    """Every task of a class-incremental benchmark holds the same number of classes, every class is
    in one task, the same seed gives the same tasks, and the classes seen after a task are those
    of the tasks so far in their order."""
    split = task_classes(tasks * size, tasks, seed)
    assert [len(task) for task in split] == [size] * tasks
    in_task_order = [label for task in split for label in task]
    assert sorted(in_task_order) == list(range(tasks * size))
    assert split == task_classes(tasks * size, tasks, seed)
    up_to = data.draw(st.integers(0, tasks))
    assert seen_classes(split, up_to) == in_task_order[: up_to * size]


@given(st.integers(2, 12), st.integers(0, 9), st.integers(0, 2**32 - 1), st.data())
def test_a_number_of_tasks_that_leaves_classes_over_stops(tasks, size, seed, data):
    """A number of tasks that does not divide the number of classes stops the run instead of
    dropping classes."""
    classes = tasks * size + data.draw(st.integers(1, tasks - 1))
    with pytest.raises(ValueStop):
        task_classes(classes, tasks, seed)


@st.composite
def phases_of_triples(draw):
    """Draw the triplets of some phases, each an image, a wav, and the classes of its clip in that
    phase, of which there is at least one. Each phase has classes of its own, and one clip may be in
    several phases."""
    clips = st.tuples(st.integers(0, 20), st.sets(st.integers(0, 3), min_size=1, max_size=2))
    phases = draw(
        st.lists(st.lists(clips, max_size=12, unique_by=lambda clip: clip[0]), max_size=4)
    )
    return [
        [
            (
                f"{clip}.jpg",
                f"{clip}.wav",
                [f"class {number} of phase {phase}" for number in sorted(numbers)],
            )
            for clip, numbers in triples
        ]
        for phase, triples in enumerate(phases)
    ]


def per_class(triples):
    """Count the triplets of each class, a triplet counting for the first of its classes only."""
    return Counter(labels[0] for _, _, labels in triples)


def drawn_once(drawn, available):
    """Return whether every drawn triplet is one of ``available`` and is drawn only once."""
    identities = [id(triple) for triple in drawn]
    return len(set(identities)) == len(drawn) and set(identities) <= set(map(id, available))


def begins_with_shares(drawn, supply, share):
    """Return whether ``drawn`` begins with ``share`` triplets of each class, or with all that
    ``supply`` counts of it, one class after the other."""
    expected = [label for label, count in supply.items() for _ in range(min(share, count))]
    return [labels[0] for _, _, labels in drawn[: len(expected)]] == expected


@given(phases_of_triples(), st.integers(0, 40))
def test_unbalanced_exemplars_are_the_first_of_each_phase(phases, memory_size):
    """Without balancing, the exemplar memory holds the same number of clips from the front of every
    previous phase, or all clips of a phase with fewer."""
    exemplars = build_exemplars(phases, memory_size)
    share = memory_size // len(phases) if phases else 0
    expected = [triple for phase in phases for triple in phase[:share]]
    assert list(map(id, exemplars)) == list(map(id, expected))


#: Twelve clips that alternate between two classes. A memory for all of them gives each class a
#: share of six.
TWO_CLASSES = [
    (f"{clip}.jpg", f"{clip}.wav", [f"class {clip % 2} of phase 0"]) for clip in range(12)
]


@example([TWO_CLASSES])
@given(phases_of_triples())
def test_balanced_exemplars_fill_the_memory_evenly(phases):
    """With balancing, the exemplar memory is filled as far as pairs of clips allow, no clip of a
    phase is in it twice, and a class that has a pair left contributes at most one pair fewer than
    any other class. The equal shares of the classes come first, one class after the other."""
    available = [triple for phase in phases for triple in phase]
    in_pairs = {label: count - count % 2 for label, count in per_class(available).items()}
    for memory_size in range(len(available) + 3):
        exemplars = build_exemplars(phases, memory_size, balancing=True)
        assert drawn_once(exemplars, available)
        held = per_class(exemplars)
        assert all(count % 2 == 0 for count in held.values())
        assert len(exemplars) == min(memory_size - memory_size % 2, sum(in_pairs.values()))
        share = memory_size // len(in_pairs) if in_pairs else 0
        assert begins_with_shares(exemplars, in_pairs, share - share % 2)
        largest = max(held.values(), default=0)
        assert all(
            held[label] == count or held[label] >= largest - 2 for label, count in in_pairs.items()
        )


@st.composite
def one_phase(draw):
    """Draw the triplets of one phase in any order, up to six for each of up to four classes."""
    sizes = draw(st.lists(st.integers(1, 6), max_size=4))
    numbers = [number for number, size in enumerate(sizes) for _ in range(size)]
    return [
        (f"{clip}.jpg", f"{clip}.wav", [f"class {number}", f"class {number + 1}"])
        for clip, number in enumerate(draw(st.permutations(numbers)))
    ]


@given(one_phase(), st.integers())
def test_the_current_phase_is_drawn_evenly(available, seed):
    """The draw for a fit takes the number of clips asked for, or all when the phase has fewer, no
    clip twice, and with balancing a class that has a clip left gives at most one clip fewer than
    any other class. The equal shares of the classes then come first, one class after the other."""
    supply = per_class(available)
    for target, balanced in itertools.product(range(len(available) + 3), (False, True)):
        state = random.getstate()
        random.seed(seed)
        try:
            drawn = draw_current_phase(available, target, balanced=balanced)
        finally:
            random.setstate(state)
        assert drawn_once(drawn, available)
        assert len(drawn) == min(target, len(available))
        if balanced:
            taken = per_class(drawn)
            assert begins_with_shares(drawn, supply, target // len(supply) if supply else 0)
            largest = max(taken.values(), default=0)
            assert all(
                taken[label] == count or taken[label] >= largest - 1
                for label, count in supply.items()
            )


@given(CLIP_IDS, SECONDS, SECONDS)
def test_every_wav_form_gives_the_clip_id(clip, start, end):
    """A wav is paired with its clip under each of the three forms of its name, also when the id
    begins with a Y, an underscore, or a hyphen."""
    for stem in (f"Y{clip}", clip, f"{clip}_{start}_{end}"):
        assert wav_clip_id(f"wav/{stem}.wav") == clip


@given(st.text(string.ascii_letters, min_size=2 * YT_ID_LENGTH, max_size=2 * YT_ID_LENGTH))
def test_a_wav_name_of_another_length_has_no_clip_id(letters):
    """A name of letters that is neither an id nor a Y followed by an id belongs to no clip, so the
    file is skipped and never paired with a wrong clip."""
    for length in range(len(letters) + 1):
        stem, expected = letters[:length], None
        if length == YT_ID_LENGTH:
            expected = stem
        elif length == YT_ID_LENGTH + 1 and stem.startswith("Y"):
            expected = stem[1:]
        assert wav_clip_id(f"wav/{stem}.wav") == expected


@given(
    CLIP_IDS,
    st.integers(0, YT_ID_LENGTH - 1),
    st.characters(exclude_characters=ID_CHARACTERS + "/", exclude_categories=["Cs"]),
    SECONDS,
    SECONDS,
)
def test_a_wav_name_with_another_character_has_no_clip_id(clip, position, other, start, end):
    """A name whose id holds a character that no YouTube id holds belongs to no clip."""
    clip = clip[:position] + other + clip[position + 1 :]
    for stem in (f"Y{clip}", clip, f"{clip}_{start}_{end}"):
        assert wav_clip_id(f"wav/{stem}.wav") is None


@given(CLIP_IDS, st.text(ID_CHARACTERS + ".", max_size=12), st.integers(0, YT_ID_LENGTH - 1))
def test_an_image_name_begins_with_the_clip_id(clip, rest, length):
    """An image belongs to the clip whose id its name begins with, and a name too short for an id
    belongs to none."""
    assert extract_yt_id(f"img/{clip}{rest}") == clip
    assert extract_yt_id(f"img/{clip[:length]}") is None


@st.composite
def wav_listings(draw):
    """Draw a list of wav paths, each with the clip it belongs to, or None for a name in no form.
    Few clips are drawn, so that one has several wavs."""
    clips = draw(st.lists(CLIP_IDS, min_size=1, max_size=3))
    forms = st.sampled_from(["Y{}", "{}", "{}_0_10", "{}_30.000_40.000"])
    of_a_clip = st.builds(
        lambda form, clip: (form.format(clip), clip), forms, st.sampled_from(clips)
    )
    of_no_clip = st.sampled_from(["notes", "silence"]).map(lambda stem: (stem, None))
    folders = st.sampled_from(["wav", "more/wav"])
    listing = draw(st.lists(st.tuples(folders, of_a_clip | of_no_clip), max_size=10))
    return [(f"{folder}/{stem}.wav", clip) for folder, (stem, clip) in listing]


@given(wav_listings())
def test_the_last_wav_of_a_clip_is_kept(listing):
    """A clip with several wavs always gets the last one in the order of the list, and the files
    that belong to no clip are reported in that order, none left out."""
    lookup, skipped = build_wav_lookup([path for path, _ in listing])
    assert lookup == {clip: path for path, clip in listing if clip is not None}
    assert skipped == [path for path, clip in listing if clip is None]


#: The lines of a segment table: rows of a clip id, a start, an end, and labels, and lines of text
#: that hold no row.
TABLES = st.lists(
    st.tuples(CLIP_IDS, SECONDS, SECONDS, st.lists(LABELS, min_size=1, max_size=3))
    | st.sampled_from(["", "# YTID, start_seconds, labels"])
)


def as_published(clip, start, end, labels):
    """Return a row as AudioSet writes it, with a space after each comma between fields and the
    labels quoted as one field."""
    return f'{clip}, {start}, {end}, "{",".join(labels)}"\n'


def as_saved_again(clip, start, end, labels):
    """Return a row as Python's csv writer writes it, which is the form a spreadsheet writes."""
    row = io.StringIO()
    csv.writer(row).writerow([clip, start, end, ",".join(labels)])
    return row.getvalue()


@given(TABLES)
def test_a_segment_table_reads_the_same_in_both_spellings(table):
    """The table as AudioSet publishes it and the same table saved again from a spreadsheet give
    every clip the labels written for it, with comments and empty lines skipped."""
    expected = {line[0]: line[3] for line in table if not isinstance(line, str)}
    for spelling in (as_published, as_saved_again):
        text = "".join(f"{line}\n" if isinstance(line, str) else spelling(*line) for line in table)
        with tempfile.TemporaryDirectory() as folder:
            assert read_label_csv(written(folder, text)) == expected


@given(st.lists(CLIP_IDS, max_size=4), st.data())
def test_a_clip_list_is_the_set_of_its_lines(clips, data):
    """A clip list edited by hand keeps the same clips. An id listed twice, an empty line, and a
    space around an id change nothing."""
    entries = data.draw(st.permutations(clips + data.draw(st.lists(st.sampled_from([*clips, ""])))))
    lines = [data.draw(PADDING) + entry + data.draw(PADDING) for entry in entries]
    with tempfile.TemporaryDirectory() as folder:
        assert read_clip_list(written(folder, "\n".join(lines))) == set(clips)


@given(st.integers(1, 4096), st.integers(1, 64), st.data())
def test_the_ranks_share_the_batch_evenly(share, ranks, data):
    """The batches of all ranks add up to the configured batch size, and a batch size that the ranks
    cannot share evenly stops the run instead of being rounded."""
    assert split_batch(share * ranks, ranks) == share
    remainder = data.draw(st.integers(0, ranks - 1))
    if remainder:
        with pytest.raises(ValueError):
            split_batch(share * ranks + remainder, ranks)
