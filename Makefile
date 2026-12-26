# Every check this repository makes is defined here, so a human and any automation run
# the same thing.
.PHONY: help test test-library test-paper test-properties smoke lint contracts deadcode proof types check mutation

PYTHON ?= python

# A check that cannot run must not pass, so a missing dev tool stops its target with the
# install command.
INSTALL = pip install -e ".[dev,analysis]", or uv sync --locked --extra dev --extra analysis
need = @$(PYTHON) -c "import $(1)" >/dev/null 2>&1 || { echo '$(2) is not installed for $(PYTHON). Install the dev tools with $(INSTALL).'; exit 1; }

help:
	@echo "test          test-library, then test-paper"
	@echo "test-library  the code on toy models and small corpora: blending, the backbone wrappers, paths, phases, tables, clip ids, method arithmetic, the shared stops, the data readers, the evaluation, the training loop, the configuration layers, the fit, the analysis, the rule against replacing results, the artifact runner, the two class-incremental benchmarks"
	@echo "test-paper    the paper's configuration: the README chain, the method settings, the settings of every run, the clip lists, the backbone, the guards, the resolved checkpoint paths"
	@echo "smoke         the whole pipeline on synthetic data: the integration test (tests/smoke.sh)"
	@echo "lint          ruff check and ruff format --check over the whole tree, plus the greps for tracked build artifacts and debugger hooks"
	@echo "contracts     the import rules of pyproject.toml (import-linter)"
	@echo "deadcode      unused names, with the reviewed exceptions in tests/vulture_whitelist.py (vulture)"
	@echo "proof         Propositions 1 and 2 and Eq. 4 of the paper, checked symbolically (SymPy)"
	@echo "types         the types of alphawise, with the flags of --strict for its core modules (mypy)"
	@echo "test-properties  the blend, the configuration layers, and the data rules on generated inputs (Hypothesis)"
	@echo "check         lint, contracts, deadcode, proof, types, test-properties, then test"
	@echo "mutation      the mutants of the core modules against tests/library and tests/properties, then the survivors against tests/mutation_survivors.tsv (mutmut, minutes of CPU, not part of check)"

test:
	@$(MAKE) --no-print-directory test-library
	@$(MAKE) --no-print-directory test-paper

test-library:
	@for test in tests/library/test_*.py; do echo "$(PYTHON) $$test"; $(PYTHON) "$$test" || exit 1; done

test-paper:
	@echo "These tests pin the paper's configuration. A failure after a deliberate change of that configuration is expected."
	@for test in tests/paper/test_*.py; do echo "$(PYTHON) $$test"; $(PYTHON) "$$test" || exit 1; done

smoke:
	PYTHON=$(PYTHON) bash tests/smoke.sh

# ruff checks the code and its formatting. The two greps after it need only git and grep.
lint:
	$(call need,ruff,ruff)
	@status=0; \
		$(PYTHON) -m ruff check alphawise scripts experiments tests || status=$$?; \
		$(PYTHON) -m ruff format --check . || status=$$?; \
		exit $$status
	@if tracked=$$(git ls-files 2>&1); then \
		! echo "$$tracked" | grep -E '__pycache__|\.pyc$$|\.DS_Store$$' \
			|| { echo "build artifacts are tracked"; exit 1; }; \
	elif [ -e .git ]; then \
		echo "$$tracked"; \
		echo "git cannot list the tracked files of this repository, so the check for tracked build artifacts cannot run."; \
		exit 1; \
	else \
		echo "This folder is not a git repository, so no file is tracked and the check for tracked build artifacts does not apply."; \
	fi
	@grep -rn "import pdb\|breakpoint()" alphawise/ scripts/; status=$$?; \
		[ $$status -ne 0 ] || { echo "debugger hooks are present"; exit 1; }; \
		[ $$status -eq 1 ] || { echo "grep could not read every file under alphawise/ and scripts/, so the check for debugger hooks cannot run."; exit 1; }

# The import rules of pyproject.toml. No cache folder is written into the tree.
contracts:
	$(call need,importlinter,import-linter)
	@$(PYTHON) -c "import sys; from importlinter.cli import lint_imports; sys.exit(lint_imports(no_cache=True, no_logo=True))"

# Unused names. tests/vulture_whitelist.py lists the reviewed exceptions.
deadcode:
	$(call need,vulture,vulture)
	@$(PYTHON) -m vulture

# The paper's propositions and Eq. 4, checked symbolically. verify_theory.py checks the same
# statements on random instances.
proof:
	$(call need,sympy,sympy)
	@$(PYTHON) experiments/analysis/prove_theory.py

# The types of alphawise. The settings are in [tool.mypy] of pyproject.toml. mypy reads the types
# that matplotlib ships, so the check needs the analysis extra too.
types:
	$(call need,mypy,mypy)
	$(call need,matplotlib,matplotlib)
	@$(PYTHON) -m mypy

# The rules of the blend, the configuration, and the data on generated inputs. The settings are in
# tests/properties/conftest.py.
test-properties:
	$(call need,hypothesis,hypothesis)
	$(call need,pytest,pytest)
	@$(PYTHON) -m pytest tests/properties -q -p no:cacheprovider

# Every check except smoke and mutation, cheapest first, stopping at the first failure.
check:
	@$(MAKE) --no-print-directory lint
	@$(MAKE) --no-print-directory contracts
	@$(MAKE) --no-print-directory deadcode
	@$(MAKE) --no-print-directory proof
	@$(MAKE) --no-print-directory types
	@$(MAKE) --no-print-directory test-properties
	@$(MAKE) --no-print-directory test

# A release check. Every survivor needs a verdict in tests/mutation_survivors.tsv, and the
# settings are in [tool.mutmut] of pyproject.toml. The mutants run in forked processes. CUDA
# fails in these, so the run sees no GPU, and the numeric libraries get one thread each.
MUTATION_CHILDREN ?= 4
mutation:
	$(call need,mutmut,mutmut)
	$(call need,hypothesis,hypothesis)
	@[ ! -e mutants ] || { echo "mutants/ holds an earlier run, whose results may not fit the present tests. Move it away and run make mutation again."; exit 1; }
	@patterns=$$($(PYTHON) tests/mutation_survivors.py --patterns) && \
		CUDA_VISIBLE_DEVICES= HYPOTHESIS_PROFILE=mutation \
		OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
		$(PYTHON) -m mutmut run --max-children $(MUTATION_CHILDREN) $$patterns
	@$(PYTHON) tests/mutation_survivors.py
