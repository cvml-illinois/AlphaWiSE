"""The verdict of `make mutation`: every mutant that no test kills needs a row in
tests/mutation_survivors.tsv.

A mutant is a copy of the code with one small change, made by mutmut. A test kills it by failing
on the changed code. This script reads the result of every mutant, prints one line for each
mutant, each row of the table, and each module or function named below that does not fit, and
exits 1 if there is one.

    python tests/mutation_survivors.py                    the run in mutants/
    python tests/mutation_survivors.py FOLDER FOLDER ...  a run in parts, the mutants/ of each
    python tests/mutation_survivors.py --patterns 037     the names that `mutmut run` takes for
                                                          one part

A part holds the mutants whose number ends in one of its digits. Without digits the names are
those of a whole run. All parts together give the same result as a whole run.
"""

import argparse
import ast
import csv
import difflib
import json
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TABLE = REPO / "tests/mutation_survivors.tsv"

# Every mutant of these modules is judged. mutmut makes no mutant of a function that holds nothing
# it can change, nor of one with a decorator other than staticmethod or classmethod. The type check
# holds the same modules to the flags of --strict.
CORE = (
    "alphawise.naming",
    "alphawise.utils.checks",
    "alphawise.config",
    "alphawise.data.clip_files",
    "alphawise.data.roots",
    "alphawise.fusion.blend",
)
# The functions that hold the rules which the tests of tests/properties state, and check_phase. A
# mutant of them may survive only if it is equivalent. Outside CORE only their mutants are judged.
RULE_FUNCTIONS = {
    "alphawise.fusion.blend": (
        "encode_name",
        "decode_name",
        "blend",
        "sigmoid_alphas",
        "_initial_logit",
        "_frozen",
        "TensorWiseBlend.__init__",
        "TensorWiseBlend.blended",
        "TensorWiseBlend.materialize",
    ),
    "alphawise.config": (
        "read_yaml",
        "read_set_value",
        "_represent_text",
        "Config.dump",
        "load",
        "_report_resets",
        "_as_yaml",
        "_merge",
        "_assign",
        "_interpolate",
        "_expand",
    ),
    "alphawise.data.clip_files": (
        "extract_yt_id",
        "wav_clip_id",
        "build_wav_lookup",
        "read_label_csv",
    ),
    "alphawise.data.roots": ("read_phase_classes",),
    "alphawise.data.audioset": (
        "read_clip_list",
        "phase_label_ids",
        "check_phase",
        "build_exemplars",
    ),
    "alphawise.data.fusion_memory": ("draw_current_phase",),
    "alphawise.continual_cls.datasets": ("task_classes", "seen_classes"),
    "alphawise.utils.dist": ("split_batch",),
}
# The rule functions without a mutant, since mutmut changes nothing in their one statement. This
# script says nothing about their tests. It fails when another rule function has no mutant, and when
# one of these has a mutant.
WITHOUT_MUTANT = {
    ("alphawise.fusion.blend", "TensorWiseBlend.materialize"),  # It has a decorator as well.
    ("alphawise.continual_cls.datasets", "seen_classes"),
}
EQUIVALENT, BEYOND, WORDING = "equivalent", "beyond the CPU suite", "wording"

# The character that mutmut puts around the class in the name of a method's mutant.
CLASS_MARK = "\u01c1"

# The exit codes that mutmut 3.10.0 records for a mutant. Any other code is an unexpected end.
KILLED = (1, 3)
NOT_KILLED = {0: "survived", 5: "is reached by no test", 33: "is reached by no test"}
NOT_KILLED |= dict.fromkeys((24, -24, 36, 152, 255), "timed out")
NOT_RUN = ("was not run", "")


def patterns(digits):
    """Return the name patterns of the mutants in scope whose number ends in one of ``digits``, or
    of all of them without digits."""
    functions = [f"{module}.x*" for module in CORE]
    for module, names in RULE_FUNCTIONS.items():
        if module not in CORE:
            functions += [f"{module}.x_{name}" for name in names]
    return [f"{function}__mutmut_*{digit}" for function in functions for digit in digits or [""]]


def function_of(mutant):
    """Return the module and the function that a mutant changes. mutmut gives the third mutant of a
    function ``f`` the name ``x_f__mutmut_3``, and the name of a method follows the name of its
    class."""
    module, _, name = mutant.rpartition("__mutmut_")[0].rpartition(".")
    return module, name[2:].replace(CLASS_MARK, ".")


def functions_in(source):
    """Yield the functions of a module under the names that ``function_of`` gives them."""
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef):
            yield node.name
        elif isinstance(node, ast.ClassDef):
            methods = (item for item in node.body if isinstance(item, ast.FunctionDef))
            yield from (f"{node.name}.{method.name}" for method in methods)


def is_rule(mutant):
    module, function = function_of(mutant)
    return function in RULE_FUNCTIONS.get(module, ())


def change_of(mutant, source, spans):
    """Return the lines that a mutant removes and adds. The mutated source file holds every mutant
    of a function, and the function without a change as ``..._mutmut_orig``."""
    mutated = mutant.rpartition(".")[2]
    function = function_of(mutant)[1].rpartition(".")[2]
    versions = []
    for name in (mutated.rpartition("__mutmut_")[0] + "__mutmut_orig", mutated):
        start, end = spans[name]
        versions.append([line.replace(name, function, 1) for line in source[start - 1 : end]])
    diff = list(difflib.unified_diff(*versions, n=0, lineterm=""))[2:]
    return " | ".join(f"{line[0]} {line[1:].strip()}" for line in diff if not line.startswith("@@"))


def read_run(folders):
    """Return the result of every mutant in scope, which is None for a killed mutant and otherwise
    how it ended and its change."""
    results = {}
    for meta in sorted(path for folder in folders for path in Path(folder).rglob("*.py.meta")):
        codes = json.loads(meta.read_text(encoding="utf-8"))["exit_code_by_key"]
        index = json.loads(meta.with_suffix(".spans").read_text(encoding="utf-8"))
        assert index["version"] == 1, f"{meta.with_suffix('.spans')} has an unknown format"
        source = meta.with_suffix("").read_text(encoding="utf-8").split("\n")
        for mutant, code in codes.items():
            if function_of(mutant)[0] not in CORE and not is_rule(mutant):
                continue
            # Each part of a run lists every mutant and holds results only for its own.
            if code is None:
                results.setdefault(mutant, NOT_RUN)
            elif code not in KILLED:
                how = NOT_KILLED.get(code, f"ended with exit code {code}")
                results[mutant] = (how, change_of(mutant, source, index["spans"]))
            elif results.get(mutant, NOT_RUN) == NOT_RUN:
                results[mutant] = None
    return results


def read_table():
    with TABLE.open(encoding="utf-8", newline="") as lines:
        rows = (line for line in lines if not line.startswith("#"))
        return list(csv.DictReader(rows, delimiter="\t", quoting=csv.QUOTE_NONE, restval=""))


def misfits_of_scope(results):
    """Yield one line wherever the modules and functions named above do not fit the code,
    pyproject.toml, or the run, so that none of them can leave the check unnoticed, for example
    after a change of its name or with a new decorator."""
    tools = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["tool"]
    files = {module: module.replace(".", "/") + ".py" for module in (*CORE, *RULE_FUNCTIONS)}
    if set(tools["mutmut"]["only_mutate"]) != set(files.values()):
        yield (
            "only_mutate of [tool.mutmut] in pyproject.toml differs from the files of CORE and "
            "RULE_FUNCTIONS."
        )
    for table in tools.get("mypy", {}).get("overrides", []):
        if table.get("disallow_untyped_defs") and set(table["module"]) != set(CORE):
            yield "The strict modules of [tool.mypy] in pyproject.toml differ from CORE."
    mutated = {function_of(mutant) for mutant in results}
    for module in sorted(files.keys() - {module for module, _ in mutated}):
        yield f"{module} has no mutant in this run."
    defined = {
        (module, name)
        for module, file in files.items()
        for name in functions_in((REPO / file).read_text(encoding="utf-8"))
    }
    rules = {(module, name) for module, names in RULE_FUNCTIONS.items() for name in names}
    for module, name in sorted((rules | WITHOUT_MUTANT) - defined):
        yield f"{module} has no function {name}."
    for module, name in sorted((rules & defined) - mutated - WITHOUT_MUTANT):
        yield f"{module} has no mutant of the rule function {name} in this run."
    for module, name in sorted((WITHOUT_MUTANT & defined) - (rules - mutated)):
        yield f"WITHOUT_MUTANT names {module}.{name}, which has a mutant or is no rule function."


def misfits_of_results(results, rows):
    """Yield one line for each mutant that was not run or that needs a row and has none, and for
    each row that fits no mutant of the run or does not settle its mutant."""
    judged = [row["mutant"] for row in rows]
    for mutant, result in sorted(results.items()):
        if result == NOT_RUN:
            yield f"{mutant} was not run."
        elif result and mutant not in judged:
            yield f"{mutant} {result[0]} and has no row: {result[1]}"
    for row in rows:
        mutant, result = row["mutant"], results.get(row["mutant"], NOT_RUN)
        if judged.count(mutant) > 1:
            yield f"{mutant} has more than one row."
        if mutant not in results:
            yield f"{mutant} has a row, and the run has no such mutant."
        elif result is None:
            yield f"{mutant} has a row, and a test kills it now."
        elif result != NOT_RUN and result[1] != row["change"]:
            yield f"{mutant} has a row for another change. Its change now: {result[1]}"
        if row["verdict"] not in (EQUIVALENT, BEYOND, WORDING):
            yield f"{mutant} has the unknown verdict {row['verdict']!r}."
        elif is_rule(mutant) and row["verdict"] != EQUIVALENT:
            yield f"{mutant} changes a rule function and is not equivalent, so it needs a test."
        if not row["reason"]:
            yield f"{mutant} has a row without a reason."
        if row["verdict"] == BEYOND and not row["check"]:
            yield f"{mutant} has a row that names no check beyond the CPU suite."


def only_digits(text):
    if text.strip("0123456789"):
        raise argparse.ArgumentTypeError(f"{text!r} is not a list of digits")
    return text


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("folders", nargs="*", default=[REPO / "mutants"])
    parser.add_argument("--patterns", nargs="?", const="", type=only_digits, metavar="DIGITS")
    args = parser.parse_args()
    if args.patterns is not None:
        print(*patterns(args.patterns))
        return 0
    results = read_run(args.folders)
    rows = read_table()
    lines = [*misfits_of_scope(results), *misfits_of_results(results, rows)]
    print(*lines, sep="\n", end="\n" if lines else "")
    killed = list(results.values()).count(None)
    print(f"{len(results)} mutants, {killed} killed, {len(rows)} rows, {len(lines)} misfits")
    return 1 if lines else 0


if __name__ == "__main__":
    raise SystemExit(main())
