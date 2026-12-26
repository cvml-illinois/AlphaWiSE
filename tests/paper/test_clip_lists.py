"""The clip list each configuration of the paper names, and the two shipped lists.

python tests/paper/test_clip_lists.py      (or: python -m pytest tests)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alphawise.config import config_dir, load  # noqa: E402
from alphawise.data.roots import DataRoots  # noqa: E402
from support import FIRST_LIST, REPO, SECOND_LIST, repository_stand_in  # noqa: E402


def test_list_of_each_method():
    """The base config names the first list and the three baseline overlays the second; a
    relative list is read under the configs directory; the eval split keeps every clip."""
    first, second = config_dir() / FIRST_LIST, config_dir() / SECOND_LIST
    with repository_stand_in():
        for method, expected in (
            ("bootstrap", first),
            ("normal", first),
            ("ewc", first),
            ("lwf", first),
            ("icarl", second),
            ("der", second),
            ("cclip", second),
        ):
            cfg = load(f"method/{method}.yaml", env={})
            assert DataRoots.from_config(cfg, "train").clip_list == expected, method
            assert DataRoots.from_config(cfg, "eval").clip_list is None, method
        fusion = load("fusion/normal_ewc.yaml", env={})
        assert DataRoots.from_config(fusion, "train").clip_list == first
        # The synthetic smoke keeps every clip; a baseline overlay loads after it.
        smoke = "experiments/paper/artifacts/smoke.yaml"
        for method in ("bootstrap", "normal", "ewc"):
            assert load(REPO / smoke, f"method/{method}.yaml", env={})["data.train_clips"] is None
        assert load(REPO / smoke, "method/icarl.yaml", env={})["data.train_clips"] == SECOND_LIST
    clips = {}
    for path in (first, second):
        lines = path.read_text().splitlines()
        assert lines == sorted(set(lines)), path
        assert all(len(clip) == 11 for clip in lines), path
        clips[path] = set(lines)
    assert not clips[first] & clips[second], "the two lists share no clip"


if __name__ == "__main__":
    test_list_of_each_method()
    print(
        "clip lists OK: each overlay names its list, the two shipped lists are sorted, unique "
        "and disjoint"
    )
