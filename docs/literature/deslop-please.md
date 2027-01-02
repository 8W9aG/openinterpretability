# deslop-please: an opinionated linter for sloppy code

**Citation.** Deterministic Machines, Inc. (GitHub organization `deterministic-machines`). "deslop-please: an opinionated linter for sloppy code". Repository, version v0.3.0, 17 December 2026. First commit, 22 November 2026. [Code](https://github.com/deterministic-machines/deslop-please), [release v0.3.0](https://github.com/deterministic-machines/deslop-please/releases/tag/v0.3.0). MIT License, Copyright (c) 2026 Deterministic Machines, Inc. The repository links no paper, blog post or talk. The README cites John Ousterhout's *A Philosophy of Software Design* for "deep modules, narrow interfaces". One source comment cites Miller (1956) for the number 7. No file names the authors. GitHub lists XiangpengHao with 78 commits, dsudomoin with 15, and 18 other contributors with 3 or fewer.

**Status.** Used. `scripts/check_import_cycles.py` (#16384) enforces the sibling-module `module-cycle` rule on `openinterpretability/` with a ratchet baseline. The measures below show 32 module-cycle circles, 2 tangles, 34 field leaks and 3 shallow modules in the Python code.

**Read.** On 2026-12-31, a model read the `main` branch at commit `a2945f2f` (release v0.3.0) through `web_fetch`. It read the README, `Cargo.toml`, `LICENSE`, `docs/ir.md`, all seven `src/lint/*.rs` modules, the Python language tables, the graph, escape and fresh analysis, `src/main.rs`, and `tests/end_to_end.rs`. It reported the source's own text for those files. It listed but did not read the 171 fixture files, the 87 variant files, most tree-sitter code, and the SVG figures. We also downloaded the released aarch64-apple-darwin v0.3.0 binary, checked its SHA-256, and ran it on this checkout.

## Summary

**Claim.** deslop-please is a linter for code structure. It reports seven kinds of problem and follows Ousterhout's "deep modules, narrow interfaces". It only reports. A person or an agent makes each fix.

**Method.**

- **Parser.** It reads Rust, TypeScript (and JavaScript), Go, Python, Swift, Java, Kotlin and C++ with tree-sitter. It needs no compiler, language server or external tool process. A Rust run reads one target and feature set. A C++ run needs CMake or root source files, unless the caller names `--lang cpp`.
- **IR.** It lowers the workspace to a language-independent intermediate form. Each lint reads that form. `--write-ir` and `--from-ir` save and load it.
- **Output.** It prints rustc-style text, JSON or SARIF 2.1.0. Exit code 0 means no diagnostic remains, 1 means a diagnostic remains, and 2 means a usage or load error. An allow file lists `<lint> <key>`, and `--update-allow` writes it. `--ignore` drops a lint. No threshold has a flag or a config file.
- **`module-cycle`.** Sibling modules under a common parent use each other in a circle. A Tarjan SCC of at least two modules reports. Tests, module items, ancestor-descendant links and cross-workspace links do not count.
- **`tangle`.** A thing is a type with all its `impl` blocks, a free function, or a free constant or static. Things that know each other in a circle form a tangle when they span more than one module or number more than 7. Wrappers such as forwarders and accessors do not hide a use. Tests do not count.
- **`field-leak`.** A type keeps at least one field to itself and has a non-constructor `self` method that uses a field. The lint reports a field that outside code writes, borrows mutably, indexes or calls a method on. It sees through getters, setters and wrappers. A plain read or copy is no leak. Marker fields and fields that the language makes public in Rust, Go, Java, Kotlin, Swift or C++ do not count as kept.
- **`shallow-module`.** A crate or a module with child modules shows more than 7 working functions. It also shows at least as many as it hides. One list has more than 7 things or more than 7 functions of one thing. Leaf modules are not judged. Tests, wrappers and trait implementation methods do not count.
- **Other lints.** `wide-directory` reports a directory with more than 15 files and directories. `long-file` reports a file with more than 2,000 lines. `time-in-test` reports test code that sleeps or reads a clock.

**Findings, as the source reports them.**

| Finding | Setting |
| --- | --- |
| 7 things or functions | `HELD_IN_MIND`, cited to Miller (1956), in `tangle` and `shallow-module` |
| hidden ≤ shown | `BREAK_EVEN = 1` in `shallow-module` |
| 15 entries | `wide-directory` limit (`MOST_MEMBERS = 15`) |
| 2,000 lines | `long-file` limit (`MOST_LINES = 2_000`) |
| 8 things in one ring report | `tangle` fixture test, above the limit of 7 |
| 9 of 15 functions shown report | `shallow-module` fixture test |
| 2,000 lines pass, 2,001 report | `long-file` test |
| 15 entries pass, 16 report | `wide-directory` test |
| 23 fixture families, 171 files | `tests/fixtures/` |
| 87 variant files | `tests/variants/` |
| zero diagnostics on its own repo | CI self-lint with no allow file, badge reads `ok` |

## Where the claims go beyond the evidence

**No result from real code.** The evidence is 23 fixture families with 171 files, 87 variant files, and a badge from the authors' own repository. The repository gives no precision, recall or defect count against a human review. A clean self-lint shows only that the tool accepts its own thresholds.

**The cap of 7 has no source for code.** The source takes 7 from Miller (1956). That study measures how many items a person holds in mind, not how many functions a module shows. No test changes 7 and measures whether 8 things or functions hurt a reader more than 7.

**The shallow-module rule flags package facades.** A Python `__init__.py` that re-exports names from child modules is a normal boundary. On this repo the rule flags `capability/__init__.py` (13 of 15 functions), `circuit_draws/__init__.py` (10 of 16) and `core/records/__init__.py` (60 of 89). The rule counts a function as shown when outside code uses the package's name for it. A wide public API therefore fails, even when the package hides the child modules. Ousterhout's advice is qualitative. The tool turns it into one ratio: the module hides at least as many functions as it shows.

**The analysis reads syntax, not types.** No type checker runs. The source states that C++ macros, templates, overloads, build-selected branches and include paths are outside its initial coverage. A Rust run checks one configuration. Python and TypeScript treat every attribute access as possible from anywhere (`seen_from` returns true). In Python, a normal dataclass field then looks like a leak when another module sets it. This repo's run has 34 field leaks, mostly dataclasses such as `BuildReport`. The field `Op::params` has 23 uses in 5 modules.

**A circle can be a deliberate lazy import.** A function-level import in Python breaks a module-load cycle. The lint still counts the reference as a use. On this repo, one tangle direction is a lazy import in `agents/proposer.py`, and the other is a type annotation in `agents/proposer_refine.py`. The second tangle pairs `harness/hooks.py` and `harness/sites.py` in the same way. The source gives no evidence that such a circle causes defects or slows changes.

**The fix advice has no evaluation.** The README tells agents to fix diagnostics from first principles and not with mechanical moves. The repository's tests only check that a diagnostic appears or clears. Some variants move or merge code to clear a diagnostic. Nothing measures whether an agent's fix keeps behavior, reduces future errors, or follows the advice.

The authors state the C++ limits and that the tool only reports. They do not claim a measured benefit.

## Use in this repo

**The gates check form, not module structure.** `make lint` runs ruff, vulture, strict mypy on `core/`, interrogate at 100%, and the checks below.

- `scripts/check_line_limit.py`: at most 500 lines a file and 40 lines a function.
- `scripts/check_body_comments.py`: a body of 20 lines or more needs a comment.
- `scripts/check_docstring_args.py` and `scripts/check_docstring_sections.py`: every argument, return, yield and raise has a docstring line.
- `scripts/check_folder_size.py`: at most 25 files in a package folder, with one baseline line for `openinterpretability/harness` at 83.

No step reads imports or module interfaces. `docs/development.md` lists these gates.

**A v0.3.0 run on this checkout reports 115 Python diagnostics.** We ran the released aarch64-apple-darwin v0.3.0 binary with `--lang python --json` on commit `5cbd56fe4` on 2026-12-31.

| Lint | Count | Examples |
| --- | --- | --- |
| `module-cycle` | 32 | Largest: 33 children of `openinterpretability`. Two in `scripts.arc_anneal`. |
| `tangle` | 2 | `ProposerAgent` with `refine_draft`. `NeuronHookRunner` with `site_hooks`. |
| `field-leak` | 34 | `BuildReport`. `Op::params` has 23 uses in 5 modules. `_Context::graph` has 9 uses in 5 modules. |
| `shallow-module` | 3 | `capability`, `circuit_draws` and `core.records` package `__init__.py` files. |
| `wide-directory` | 24 | `scripts/` has 529 entries and `tests/` has 853. The repo's 25-file gate covers only package folders. |
| `time-in-test` | 20 | Tests that call `time.sleep`, `datetime.now` or `time.time`. |
| `long-file` | 0 | The 500-line gate is below the 2,000-line limit. |

**The size limits cut by size, not by interface.** The 500-line file limit, 40-line function limit and 25-file folder limit split code by size. A split can make more modules, and each module has its own public functions. `shallow-module` compares shown functions with hidden functions, so it measures a different property from line count. The 3 shallow findings here are package facades, not files split to meet a line cap. Nothing in this measurement ties the repo's limits to shallow modules. If a split exports every function to its caller, the rule would flag the new module. The folder split (#16336) moved 235 modules into purpose folders. The v0.3.0 run still finds a 33-child circle at the top level.

**A Python checker now runs in lint.** deslop-please reads Python itself, and tools such as import-linter and tach also check import rules. `scripts/check_import_cycles.py` (#16384) implements the same sibling-module Tarjan SCC check in Python's standard library, with a ratchet baseline like `scripts/check_folder_size.py`.

**The AGENTS.md snippet is a different kind of instruction.** This repo's `AGENTS.md` holds only the pull request and merge rules. Gate details live in skills such as `commenting` and `work-an-issue`, which an agent loads when needed, and `make lint` enforces them. deslop-please's README gives a short `AGENTS.md` block. It tells agents to run the tool and fix from first principles, with no gate command and no baseline. The `commenting` skill asks for the reason behind a choice, which is the same aim in prose. If a module gate enters `make lint`, its procedure belongs in a skill, not in `AGENTS.md`.

**The book needs a page with the module gate.** Ousterhout's *A Philosophy of Software Design* has no page in `docs/literature/` and no line in `papers/awaiting_review.txt`. The tool quotes it once and builds all four structural rules on its vocabulary. A page on the book would test whether its definitions and examples support the thresholds. Issue #16385 queues that page. Without a module gate, the book would only repeat this page's premise.
