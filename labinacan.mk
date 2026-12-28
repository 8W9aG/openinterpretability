# The generic Make targets of an autoresearch project (#6630). The project's Makefile sets
# its values, then includes this file:
#
#   DIST_NAME     the project's distribution, which `install` reinstalls.
#   PACKAGES      its Python packages, for vulture, interrogate and Vale.
#   TEST_WRAPPER  a command that each test run goes through, or nothing.
#   BUILD_COMMAND the command that builds the site into $(DIST_DIR). It should start with
#                 $(BUILD_WRAPPER), which CI sets to a memory cap. Default: labinacan's
#                 build (labinacan.site.build, #6631).
#   CACHE_DIR_COMMAND  a command that prints the project's cache folder, for CI's caches.
#                 Default: ~/.cache/<the project's command>.
#   CSS_MODULE    the module that writes the site's stylesheet. Default: labinacan's, in
#                 the accent of [tool.labinacan.brand].
#   PROJECT_INSTALL  a target of its own steps, which `install` runs last, or nothing.
#   PROJECT_LINT  a target of its own checks, which `lint` runs, or nothing.
#   DEPLOY_PREPARE  a target of its own steps before the deploy's build, which
#                 `deploy-prepare` runs, or nothing (deploy.yml, #6992).
#
# This file holds no value of a project, so a project can take a new copy of it with no
# merge conflict (tests/test_labinacan_config.py checks that).

ifndef DIST_NAME
$(error Set DIST_NAME before including labinacan.mk)
endif
ifndef PACKAGES
$(error Set PACKAGES before including labinacan.mk)
endif

.PHONY: install packages cache-dir deploy-prepare test test-changed coverage mutation vulture typecheck lint lint-changed markdown shell vale ste format build css search-index serve clean

WIKI_DIR ?= wiki
DIST_DIR ?= dist
BUILD_COMMAND ?= $(BUILD_WRAPPER) uv run python -m labinacan.site.build --output-dir $(DIST_DIR)
CACHE_DIR_COMMAND ?= uv run python -c \
	"from pathlib import Path; from labinacan.config import config; print(Path.home() / '.cache' / config().command)"
CSS_MODULE ?= labinacan.site.css

# Reinstalls the project's own distribution. After a rename of the distribution (#3251), a
# plain sync removed its command with the old one.
install:
	uv sync --reinstall-package $(DIST_NAME)
	$(if $(PROJECT_INSTALL),@$(MAKE) --no-print-directory $(PROJECT_INSTALL))

# The project's Python packages, one line: the generic workflow reads them (`make -s packages`).
packages:
	@echo $(PACKAGES)

# The project's cache folder, one line: CI caches its subfolders (`make -s cache-dir`).
cache-dir:
	@$(CACHE_DIR_COMMAND)

# The project's steps that the deploy runs before its build (.github/workflows/deploy.yml).
deploy-prepare:
	$(if $(DEPLOY_PREPARE),@$(MAKE) --no-print-directory $(DEPLOY_PREPARE))

# Single-threaded in each process: the tests use tiny models, and thread pools contending
# with other jobs on the machine have hung the suite.
# The tests run side by side on TEST_WORKERS processes (pytest-xdist, #3266): `auto` is one
# per core. `make test TEST_WORKERS=0` runs them one at a time, to chase a failure that
# only shows in parallel.
# The whole output goes to logs/test-last.log too, so a hang's stack dump (pytest-timeout)
# is kept even when only the exit code was read (#4376). pipefail keeps pytest's exit code.
# A failed run's log is also copied to logs/test-failed-<UTC time>.log, because the next
# run overwrites test-last.log. A failure that shows once in many runs is then still there
# to read (#7554).
# The tests get a fresh temporary folder of their own, from mktemp, outside the repository,
# and removed when the run ends. A test that leaves a folder or file there fails the run
# (LABINACAN_TEMP_CHECK, tests/conftest.py, #7550). Leaks of tempfile.mkdtemp once filled a
# disk. A shared /tmp holds other processes' files, so only a folder of the run's own works.
TEST_WORKERS ?= auto
test:
	@mkdir -p logs
	bash -o pipefail -c 'tmp=$$(mktemp -d) && trap "rm -rf \"$$tmp\"" EXIT && TMPDIR="$$tmp" LABINACAN_TEMP_CHECK=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run $(TEST_WRAPPER) pytest -n $(TEST_WORKERS) 2>&1 | tee logs/test-last.log' \
	  || { cp logs/test-last.log "logs/test-failed-$$(date -u +%Y%m%dT%H%M%SZ).log"; exit 1; }

# Run only the tests affected by changes against BASE (default origin/main, #13458).
# Falls back to the full suite on shared infrastructure or unmapped files. Uses a local
# .coverage database when present. Set COVERAGE=1 and COVERAGE_DB=<dir> for merged coverage.
TEST_BASE = $(if $(BASE),$(BASE),origin/main)
COVERAGE ?=
COVERAGE_DB ?= .coverage
test-changed:
	@mkdir -p logs
	bash -o pipefail -c 'tmp=$$(mktemp -d) && trap "rm -rf \"$$tmp\"" EXIT && TMPDIR="$$tmp" LABINACAN_TEMP_CHECK=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run $(TEST_WRAPPER) python scripts/test_selection.py run --base $(TEST_BASE) --local --workers $(TEST_WORKERS) $(if $(COVERAGE),--coverage) $(if $(wildcard $(COVERAGE_DB)),--coverage-db $(COVERAGE_DB)) 2>&1 | tee logs/test-last.log' \
	  || { cp logs/test-last.log "logs/test-failed-$$(date -u +%Y%m%dT%H%M%SZ).log"; exit 1; }

# The suite with branch coverage (#3166) of PACKAGES: it fails below fail_under in .coveragerc.
# Then diff-cover requires fail_under in .diff-cover.toml of the lines this branch changes
# against origin/main, as CI does on a pull request (#5855). About twice as slow as `make test`, so `make test` skips it.
COVERAGE_BASE ?= origin/main
coverage:
	@mkdir -p logs
	bash -o pipefail -c 'OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run $(TEST_WRAPPER) pytest -n $(TEST_WORKERS) $(addprefix --cov=,$(PACKAGES)) --cov-context=test --cov-report=xml --cov-report=term 2>&1 | tee logs/coverage-last.log'
	uv run diff-cover coverage.xml -c .diff-cover.toml --compare-branch=$(COVERAGE_BASE)

# Mutation testing (scripts/mutation.py). With BASE, for example BASE=origin/main, it mutates
# the package files that the branch changes and runs the tests that import them (#5856).
# It runs only the mutants in the changed functions, at most 100 of them (#5857).
# Without BASE, it mutates the verdict code of [tool.mutmut] in pyproject.toml (#5763), in
# about 2 minutes. It fails when a mutant survives or no test reaches it. CI runs it with BASE
# on PRs from authors other than the maintainer (#5857). mutmut is
# pinned in the dev group (pyproject.toml). `mutmut show <name>` gives a mutant's diff.
# FILES=a.py,b.py mutates every function of those package files, with no cap, and runs the
# tests that import them: a whole module, by hand, never in CI (#6491).
# RUNS=5 runs it 5 times, each in its own test order (pytest-randomly seeds 1 to 5), and fails
# when a mutant's result changes between runs (#6359), in about 25 minutes. The plugin is
# pinned here only.
BASE ?=
FILES ?=
RUNS ?=
ORDER_PLUGIN := pytest-randomly==3.16.0
mutation:
	rm -rf mutants
	uv run $(if $(RUNS),--with $(ORDER_PLUGIN)) python scripts/mutation.py \
		$(if $(BASE),--base $(BASE)) $(if $(FILES),--files $(FILES)) $(if $(RUNS),--runs $(RUNS))

# Unused code: a name vulture finds, and vulture_whitelist.py doesn't keep, fails (#3164).
vulture:
	uv run vulture $(PACKAGES) scripts vulture_whitelist.py --min-confidence 60

# mypy, strict, on the packages in [tool.mypy] files (pyproject.toml).
typecheck:
	uv run mypy

# The project's own checks run after the generic checks of the code and before the slower
# whole-repository ones, as a target that PROJECT_LINT names.
lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run python scripts/check_line_limit.py
	uv run python scripts/check_step_comments.py
	uv run python scripts/check_body_comments.py
	uv run python scripts/check_docstring_args.py
	uv run python scripts/check_docstring_sections.py
	$(if $(PROJECT_LINT),$(MAKE) --no-print-directory $(PROJECT_LINT))
	uv run python scripts/exchange.py check
	python3 scripts/changelog.py check
	uv run python scripts/papers.py check
	python3 scripts/ifttt_lint.py
	uv run interrogate $(PACKAGES) scripts
	$(MAKE) vulture
	$(MAKE) typecheck
	$(MAKE) markdown
	$(MAKE) shell
	$(MAKE) vale
	$(MAKE) ste

# A faster `make lint` for a branch (#13789): the per-file steps run on the files that
# changed against BASE (`make lint-changed BASE=origin/main`), and a step with no changed
# file in its scope says so and is skipped. The steps that compare files with each other
# always run whole: vulture, mypy, the consistency checks, and the link check of Markdown.
# CI and `make lint` still run everything. Deleted files are left out, new files are in.
CHANGED = $(shell { git diff --name-only --diff-filter=d $$(git merge-base $(BASE) HEAD); \
	git ls-files --others --exclude-standard; } | sort -u)
changed_py = $(filter %.py,$(CHANGED))
changed_sh = $(filter %.sh,$(CHANGED))
changed_md = $(filter %.md,$(CHANGED))
# run_changed <step name>,<files>,<command>: runs the command on the files, or skips it.
run_changed = $(if $(2),$(3) $(2),@echo "skipped $(1): no changed file in its scope")
lint-changed:
	$(if $(BASE),,$(error Set BASE, for example make lint-changed BASE=origin/main))
	$(call run_changed,ruff check,$(changed_py),uv run ruff check)
	$(call run_changed,ruff format,$(changed_py),uv run ruff format --check)
	uv run python scripts/check_line_limit.py
	uv run python scripts/check_step_comments.py
	uv run python scripts/check_body_comments.py
	uv run python scripts/check_docstring_args.py
	uv run python scripts/check_docstring_sections.py
	$(if $(PROJECT_LINT),$(MAKE) --no-print-directory $(PROJECT_LINT))
	uv run python scripts/exchange.py check
	python3 scripts/changelog.py check
	uv run python scripts/papers.py check
	python3 scripts/ifttt_lint.py
	$(call run_changed,interrogate,$(filter-out tests/%,$(changed_py)),uv run interrogate)
	$(MAKE) vulture
	$(MAKE) typecheck
	uv run python scripts/check_markdown.py --changed $(changed_md)
	$(call run_changed,shell,$(changed_sh),$(SHELLCHECK))
	$(call run_changed,vale,$(filter-out tests/fixtures/vale/%,$(changed_py)),vale)
	$(call run_changed,ste,$(filter $(STE_PATHS),$(changed_md)),python3 scripts/ste_prose.py)

# Style and relative links of hand-written Markdown; see scripts/check_markdown.py.
markdown:
	uv run python scripts/check_markdown.py

# Shell scripts, with ShellCheck. The shellcheck-py dev dependency ships the binary, so
# `uv sync` installs it. git ls-files finds every tracked .sh file, so a new script is
# checked without a change here. CI sets SHELLCHECK=shellcheck: its venv is already on PATH,
# and `uv run` would sync the locked CUDA torch into it.
SHELLCHECK ?= uv run shellcheck
SHELL_PATHS ?= $(shell git ls-files -co --exclude-standard '*.sh')
shell:
	$(SHELLCHECK) $(SHELL_PATHS)

# Prose of comments and docstrings against our ASD-STE100 rules (.vale/styles/STE) and the
# APA rules (.vale/styles/APA). The fixtures of tests/test_vale_apa.py break the rules on
# purpose, so the run leaves them out. Vale is
# a Go binary, not a Python package: install it with `brew install vale` or from vale.sh.
# `make lint` runs it, so a long sentence fails locally as it does in CI.
# CI runs this target with the version pinned in .github/workflows/labinacan-ci.yml. Vale exits
# non-zero only on errors, so the STE rules that gate are at level `error`.
VALE_PATHS ?= $(PACKAGES) scripts tests
vale:
	@command -v vale >/dev/null || { echo "vale not found: brew install vale (see vale.sh)"; exit 1; }
	vale --glob='!tests/fixtures/vale/*' $(VALE_PATHS)

# Markdown prose against the structural ASD-STE100 rules: semicolons, sentences over 25
# words, synonym rotation. The linter comes with the vendored asd-ste100 skill and needs
# only the standard library. Passive voice and compound tenses are advisory and never fail.
# A ratchet: add a path here once it passes. The vendored skill's examples break the rules
# on purpose. Papers (papers/<slug>/README.md) get a looser profile, set in
# scripts/ste_prose.py: academic prose relates its claims in longer sentences, so the cap is
# 40 words with a mean of at most 25 (#4202). Every other path keeps the 25-word cap. CHANGELOG.md and its fragments (changelog.d/) are logs, so STE_LOG_PATHS skips synonym rotation
# there: Keep a Changelog requires a "Fixed" heading, and entries quote command names such
# as `verify` and `check`.
STE_PATHS ?= $(shell git ls-files -co --exclude-standard '.claude/skills/*.md' \
	':!.claude/skills/asd-ste100' 'docs/*.md' 'papers/*.md' README.md REVIEW.md CONTRIBUTING.md SECURITY.md \
	.github/pull_request_template.md)
STE_LOG_PATHS ?= CHANGELOG.md $(wildcard changelog.d/*.md)
ste:
	python3 scripts/ste_prose.py $(STE_PATHS)
	python3 .claude/skills/asd-ste100/scripts/ste-lint.py --disable synonym-rotation $(STE_LOG_PATHS)

format:
	uv run ruff format .
	uv run ruff check --fix .

build:
	$(BUILD_COMMAND)
	@$(MAKE) --no-print-directory css
	@$(MAKE) --no-print-directory search-index

# The stylesheet, from the classes the pages use (Tailwind's standalone CLI, no Node).
css:
	uv run python -m $(CSS_MODULE) --site $(DIST_DIR)

# Pagefind (a locked dev dependency, so no Node is needed) indexes dist/ for search. It reads
# a project's pagefind.yml from this folder. It goes through $(BUILD_WRAPPER) as the build
# does, so in CI the memory cap stops it with a clear error and reports its peak.
search-index:
	$(BUILD_WRAPPER) uv run python -m pagefind --site $(DIST_DIR)

serve:
	uv run python -m http.server --directory $(DIST_DIR) 8000

clean:
	rm -rf $(DIST_DIR) .pytest_cache .ruff_cache
