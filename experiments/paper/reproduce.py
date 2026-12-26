"""Regenerate or verify any artifact of the paper.

An artifact is a table or a figure, declared in ``experiments/paper/artifacts/`` as an ordered list
of steps. This script runs those steps and, with ``--verify``, additionally checks that every step
produced the files it declares. The repository ships no reference numbers or weights, so
verification is structural. It answers whether the pipeline's stages connect end to end
on your inputs, and the produced tables are then compared against the published ones by
reading the paper.

The resolved commands are always printed, so this wrapper is auditable and can be bypassed
entirely by running them directly. It never special cases a number.

    python experiments/paper/reproduce.py --list-artifacts
    python experiments/paper/reproduce.py --artifact main_comparison --verify
"""

import argparse
import glob
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from alphawise.config import ConfigError, load  # noqa: E402
from alphawise.naming import OVERWRITE_OPTION, OVERWRITE_VARIABLE  # noqa: E402
from alphawise.utils.checks import run_command  # noqa: E402

#: The artifact declarations ship next to this driver, not with the package configs.
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"

REPO_ROOT = Path(__file__).resolve().parents[2]

EXIT_OK, EXIT_MISMATCH, EXIT_MISSING = 0, 1, 2


def artifact_names() -> list[str]:
    """Return the declared artifacts in name order.

    There is one artifact per ``experiments/paper/artifacts/*.yaml``.
    """
    return sorted(p.stem for p in ARTIFACTS_DIR.glob("*.yaml"))


def describe(name: str) -> tuple[str, str]:
    """Return an artifact's paper reference and its provenance.

    The provenance is ``"unstated"`` when the artifact declares none.
    """
    cfg = load(ARTIFACTS_DIR / f"{name}.yaml")
    return cfg["artifact.paper_ref"], cfg.get("artifact.provenance", "unstated")


def resolved_steps(cfg) -> list[tuple[str, str, dict]]:
    """Flatten the step list, expanding a ``foreach`` step into one command per item.

    ``foreach: methods`` names a list elsewhere in the artifact, and every ``{item}`` in
    the command is replaced by the item. An item may be a mapping, in which case
    ``{item.key}`` addresses its fields and ``{item}`` stands for its ``id`` field, or for
    the whole mapping when it has none.
    """
    steps = []
    for step in cfg["artifact.steps"]:
        template = " ".join(step["command"].split())
        source = step.get("foreach")
        if source is None:
            steps.append((step["name"], template, step))
            continue
        for item in cfg[f"artifact.{source}"]:
            fields = item if isinstance(item, dict) else {}
            command = template
            for key, value in fields.items():
                command = command.replace(f"{{item.{key}}}", str(value))
            label = fields.get("id", item if not fields else fields)
            steps.append((f"{step['name']}[{label}]", command.replace("{item}", str(label)), step))
    return steps


#: Placeholders a command legitimately passes through, because the program it invokes
#: expands them itself once per phase.
_DEFERRED = {"{phase}"}


def unresolved(command: str) -> list[str]:
    """Return the placeholders left in a command and the module it names if that module is missing.

    The caller refuses a step with such a problem, so a broken step fails loudly before it runs.
    """
    problems = [
        token for token in re.findall(r"\{[^}]+\}|\$\{[^}]+\}", command) if token not in _DEFERRED
    ]
    module = re.search(r"python -m ([\w.]+)", command)
    if module:
        # A target is either a module file or a package with a __main__, so check both.
        stem = REPO_ROOT / module.group(1).replace(".", "/")
        if not (stem.with_suffix(".py").exists() or (stem / "__main__.py").exists()):
            problems.append(f"no module {module.group(1)}")
    return problems


def repo_path(entry: str) -> Path:
    """Return a declared input or output as the path that the steps see.

    The steps run in REPO_ROOT, so a relative entry is resolved against it and an absolute
    one is kept as it is.
    """
    return REPO_ROOT / Path(entry).expanduser()


def missing_inputs(step: dict) -> list[str]:
    """Return the declared inputs of one step that do not exist on this machine.

    An artifact names what each step needs (assets, data roots, checkpoint directories), so
    a reproducer is told every absent input of a step before that step runs, instead of
    discovering one missing path per failed run. The inputs of a later step are checked only
    after the earlier steps have run. An input that resolves to null, such as the root of a
    registry entry that declares a path in its place, names nothing to look for.
    """
    return [
        entry
        for entry in step.get("inputs", [])
        if entry is not None and not repo_path(entry.replace("{phase}", "1")).exists()
    ]


def run_steps(steps, *, dry_run: bool, overwrite: bool = False) -> int:
    """Run an artifact's resolved steps in order, stopping at the first one that fails.

    Every command is printed before it is considered, in ``--dry-run`` too, so the wrapper
    is auditable and anything it does can be rerun by hand without it. A step whose command
    still holds placeholders or names a missing module, or whose declared inputs are absent,
    is refused rather than run, which is why the return value can be ``EXIT_MISSING`` as well
    as a step's own exit code.

    A step that writes a result stops when the result already exists. ``overwrite`` lets
    the steps replace it. The option reaches them through the environment, because the
    command of a step is run as it is declared and a step without the option, such as a
    renderer, would not accept it as an argument.
    """
    environment = {**os.environ, OVERWRITE_VARIABLE: "1"} if overwrite else None
    for name, command, step in steps:
        print(f"\n$ {command}")
        problems = unresolved(command)
        if problems:
            print(f"step {name!r} is not runnable: {', '.join(problems)}", file=sys.stderr)
            return EXIT_MISSING
        if dry_run:
            continue
        absent = missing_inputs(step)
        if absent:
            print(f"step {name!r} MISSING INPUTS:", file=sys.stderr)
            for entry in absent:
                print(f"  {entry}", file=sys.stderr)
            return EXIT_MISSING
        # Run every step under the interpreter that runs this script. A bare "python"
        # would resolve against PATH, so a step could silently execute in a different
        # environment than the one the caller chose. No shell is involved. The command is
        # split into its arguments, so a resolved path is passed through unexpanded.
        argv = shlex.split(command)
        if argv[0] == "python":
            argv[0] = sys.executable
        result = subprocess.run(argv, cwd=REPO_ROOT, env=environment)
        if result.returncode:
            print(f"step {name!r} failed with exit code {result.returncode}", file=sys.stderr)
            if not overwrite:
                print(
                    f"if the step stopped at a result that exists already, pass "
                    f"{OVERWRITE_OPTION} to this command, which lets its steps replace "
                    f"their results",
                    file=sys.stderr,
                )
            return result.returncode
    return EXIT_OK


def verify_outputs(cfg) -> int:
    """Check that every step produced the files it declares, as a process exit code.

    Nothing else ships to compare against, so this is what verification means here: the
    stages connect and each one delivered its output. Whether the numbers match the paper
    is read off the produced tables against the published ones.
    """
    missing = []
    for step in cfg["artifact.steps"]:
        for output in step.get("outputs", []):
            # A foreach step declares one output pattern for all its items.
            if not glob.glob(str(repo_path(output.replace("{item}", "*")))):
                missing.append(f"{step['name']}: {output}")
    for entry in missing:
        print(f"  missing output  {entry}", file=sys.stderr)
    if missing:
        print(
            f"\nVERIFY FAILED  {len(missing)} declared outputs were not produced", file=sys.stderr
        )
        return EXIT_MISMATCH
    produced = sum(len(step.get("outputs", [])) for step in cfg["artifact.steps"])
    print(f"\nVERIFY OK  every stage produced its declared output ({produced} checked)")
    return EXIT_OK


def main(argv=None) -> int:
    """Regenerate, or regenerate and verify, one artifact or every artifact, one after another.

    The exit code is the worst seen over the artifacts visited: ``EXIT_OK``, a failing
    step's own code, ``EXIT_MISMATCH`` when a declared output was not produced, and
    ``EXIT_MISSING`` when a step is refused (a placeholder is left in its command, its module
    is missing, or a declared input is absent). An artifact whose config cannot be loaded
    ends the run at once with ``EXIT_MISSING``. Verification only runs after the steps
    succeeded and never under ``--dry-run``.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--artifact", help="name of the artifact to reproduce (see --list-artifacts)"
    )
    parser.add_argument(
        "--all", action="store_true", help="reproduce every artifact, one after another"
    )
    parser.add_argument(
        "--list-artifacts",
        action="store_true",
        help="print each artifact with its paper reference and its provenance, and stop",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="after the steps, check every declared output was produced",
    )
    parser.add_argument("--dry-run", action="store_true", help="print the commands and stop")
    parser.add_argument(
        OVERWRITE_OPTION,
        action="store_true",
        help=f"let the steps replace results that exist already; sets "
        f"{OVERWRITE_VARIABLE}=1 for the steps, and a step that has no such "
        f"option runs as before",
    )
    args = parser.parse_args(argv)

    if args.list_artifacts:
        for name in artifact_names():
            paper_ref, provenance = describe(name)
            print(f"  {name:<10} {paper_ref}  [provenance: {provenance}]")
        return EXIT_OK

    names = artifact_names() if args.all else ([args.artifact] if args.artifact else [])
    if not names:
        parser.error("pass --artifact NAME, --all, or --list-artifacts")

    worst = EXIT_OK
    for name in names:
        try:
            cfg = load(ARTIFACTS_DIR / f"{name}.yaml")
        except ConfigError as error:
            print(error, file=sys.stderr)
            return EXIT_MISSING
        print(f"\n=== artifact {name}  ({cfg['artifact.paper_ref']}) ===")
        print(f"provenance {cfg.get('artifact.provenance', 'unstated')}")
        code = run_steps(resolved_steps(cfg), dry_run=args.dry_run, overwrite=args.overwrite)
        if code == EXIT_OK and args.verify and not args.dry_run:
            code = verify_outputs(cfg)
        worst = max(worst, code)
    return worst


if __name__ == "__main__":
    run_command(main)
