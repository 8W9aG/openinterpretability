# Development

How to change the code, what CI checks on a pull request, where the code lives, and how the site is built and deployed. To run an experiment, see the README's [Run an experiment](../README.md#run-an-experiment) and [experiments.md](experiments.md).

## Commands

```bash
make install        # uv sync, then dsh, then a list of the loop harnesses
make test           # pytest, one process per core (CPU only, no downloads); TEST_WORKERS=0 runs one at a time; waits for other heavy jobs with OPENINTERPRETABILITY_HEAVY_LOCK=1, or for 4 GiB free with =memory
make test-changed   # run only tests affected by changes against BASE (default origin/main); falls back to the full suite on shared or unmapped files
make coverage       # the tests with branch coverage, at least [tool.coverage.report] fail_under, then diff-cover at 90% against origin/main (what CI runs)
make lint           # ruff (incl. docstrings), the 500-line limit, JSON and YAML, docstring coverage, types, Markdown, Vale, STE
make typecheck      # mypy, strict, on the packages in [tool.mypy] files (pyproject.toml)
make vale           # comment and docstring prose against our STE rules (needs Vale)
make mutation BASE=origin/main  # mutation testing of the package files this branch changes, before a PR
make mutation       # mutation testing of the verdict code ([tool.mutmut]), about 5 minutes, by hand only
make perf           # wall time, CPU time and peak memory of fixed workloads, against docs/analyses/perf-baseline.json
make analyses       # re-run the registry analyses in docs/analyses/ and print which numbers moved since their write-ups
make check          # registry consistency of this branch's changes (what CI's "Experiment records" job runs on a PR)
make check-all      # the same for every record (what it runs on main)
make sample-run     # build dist/ from a few real records in the wiki
make build          # build dist/ from the wiki archive, plus the Pagefind index (about 1 min with caches)
open-interpretability deploy --dist-dir dist --bucket my-r2-bucket [--delete] [--dry-run]
```

`open-interpretability build` renders the unit pages in one worker process per CPU (`--jobs`, where the platform can fork). `--jobs 1` renders them in one process. The build keeps the personal-data matches of each text on disk, in `~/.cache/openinterpretability/pii`. So a build searches only new text. `OPENINTERPRETABILITY_PII_CACHE` moves the cache, and `off` turns it off. The deploy keeps this cache between runs. The significance of each record is kept the same way, in `~/.cache/openinterpretability/build` (`OPENINTERPRETABILITY_BUILD_CACHE`). The build also keeps each unit's rendered pages, in `~/.cache/openinterpretability/unit-pages-v1` (`OPENINTERPRETABILITY_PAGE_CACHE`, #13791). The next build writes a unit's kept pages again with no render when the unit did not change. The key holds the code, the unit's records and each lookup that its render made into the shared inputs. Two such inputs are the studied pages and the sister rows. `build --full` renders every unit page and writes this cache again. `make build-equality` builds the site with the cache and then with `--full`, and fails when the two builds differ. The Build equality workflow runs it each night on the deploy's cache. The registry parquet's export keeps the columns that need a full record, such as `record_json`, for each record file, in `~/.cache/openinterpretability/registry-rows-v1` (`OPENINTERPRETABILITY_ROW_CACHE`, #14151). Its key is the file's SHA-256, the code and the takedowns. So the export loads in full only the records that changed. The two Parquet exports run in forked processes while the pages render. The build gives the same files on every run, whatever the hash seed.

**Types.** `make typecheck` runs mypy in strict mode, with the pydantic plugin. It checks only the paths in `[tool.mypy] files`, which today is `openinterpretability/core/`, the schemas that every record depends on. To widen the check, add the next package to `files`, fix its strict errors, and land both in one PR. Use `# type: ignore[<code>]` only with a comment that says why.

To see the fast lint failures before each commit, run `uvx pre-commit install` once. `.pre-commit-config.yaml` then runs ruff, the line limit and the docstring and comment checks, in about 5 s. The rest of `make lint` still runs before a push and in CI.

`make lint` and `make vale` need [Vale](https://vale.sh), which is not a Python package: `brew install vale` on macOS, or a release binary from vale.sh. `dist/index.html` opens directly from disk. Search and the SQL console need HTTP (`make serve`). No step needs Node.js: Pagefind is a locked Python dev dependency.

## Open work

Open work is in [GitHub issues](https://github.com/8W9aG/openinterpretability/issues). Linear's GitHub integration copies each issue into Linear, and it copies changes in both directions. Until 2026-11-13 the list was `TODO.md`.

Each issue has these labels:

- `area: <topic>`, for example `area: pipeline` or `area: models`.
- `priority: urgent`, `high`, `medium` or `low`.
- `protocol`, if the work changes the decision rule. Then it must bump `PROTOCOL_VERSION` (docs/PROTOCOL.md §6).
- `question`, if the issue asks a question that needs a decision.
- `release: <version>`, if the issue is planned for that release. The same issues have the milestone `v<version>`.

Each issue also has a workstream. A workstream is a Linear project, for example *Why neurons rest*. On GitHub, the [Roadmap](https://github.com/users/8W9aG/projects/2) project shows it in its Workstream field. When you find a follow-up, open an issue in the workstream that it continues. Say in it which research question it answers ([docs/research-questions.md](research-questions.md)).

Linear sets the priority and the workstream. Every hour, `scripts/linear_sync.py` copies them to the `priority:` label and to the Roadmap. If Linear has no priority, the label sets it. So give a priority label when you open an issue:

```bash
gh issue create --title "..." --body "..." --label "area: pipeline" --label "priority: medium"
```

A pull request that does an issue says `Closes #<number>`. Its changelog entry is a fragment named for the issue, `changelog.d/<number>.<type>.md` (`changelog.d/README.md`).

## Several agents at once

Several agents can work on the repository at the same time (#6725). Experiments were made for this: `choose-next-experiment` claims each neuron with a draft PR. Issues and releases use claim branches:

- **Claim before you start.** `python3 scripts/issue_state.py --claim <number>` pushes the branch `claim/issue-<number>`. GitHub refuses a push to a branch that holds another commit, so only one agent gets the claim. The other gets exit code 3 and takes the next issue. `next_issue.py` prints the claim command for each pick. A resume of an answered issue claims `claim/issue-<number>-reply-<time>`, and a release claims `claim/release-after-<last tag>`. `--unclaim <number>` drops an issue's claims after its PR merges. CI runs only on pushes to `main`, so a claim starts no workflow.
- **Post progress, or lose the claim.** An agent posts a progress update on its issue at least once per hour. Its claim lapses when 24 hours pass with no update, counted from the claim when there is none (#9630). An update is a comment that starts with a bold marker and the ID of the agent that holds the claim. No other comment renews the claim. `next_issue.py` then offers the issue, and `--claim` replaces the lapsed claim and prints the link of the last update. The push replaces only the commit that the script checked, so only one agent takes the claim over (`scripts/claim_expiry.py`). A release claim lapses by the same rule (#9898). `--claim-release` opens an issue with the title `Release after <last tag>`, sets it In Progress in Linear and prints its number, and the agent posts its progress there. `--name-release` renames it `Release <version>` when the version is chosen, and `--finish-release` closes it and sets it Released (#9927). `next_issue.py` never offers that issue. Only `--claim-release` takes a lapsed release claim over (`scripts/release_claim.py`).
- **Name the agent.** `python3 scripts/issue_state.py --whoami` prints the agent's ID, or `$OPENINTERPRETABILITY_AGENT` when it is set. The first call makes the ID from a hash of the host and the checkout, and stores it in the checkout's git directory as `agent-id`. So the ID stays the same when the host name changes (#7221). Each claim names it, and each comment gives it after its marker, for example `**Plan** (agent agent-3f9a1c2b)`.
- **Give each agent its own checkout.** Use a separate clone or a `git worktree`. Two agents in one working tree change each other's branch and files.
- **Share a machine with care.** On one machine, the agents share the GPU, the memory and the local evidence store. Only one agent at a time does training or work that measures speed. Pause the others (`open-interpretability pause`), or run that work on a second machine. Two `make test` runs at once can each take more than two minutes.

## Loops

Run long work as one fresh headless session per unit, not as one `/loop` session (#8393). `scripts/experiment-loop.sh` runs one experiment per session, and `scripts/issue-loop.sh` runs one issue per session. Each loop configures worktree-scoped SSH commit and tag signing automatically when a signing key exists (`openinterpretability.checking.signing.configure_git_signing`, skipped when `OPENINTERPRETABILITY_AUTO_SIGN=0`, #3174). A `/loop` session keeps one context across its iterations. On 2026-12-02, a `/loop /next-issue` session that had run for a week re-read about 560,000 tokens per request. A fresh session starts at a few tens of thousands.

Claude Code gives a `/loop` iteration no way to clear or compact its own context (checked on 2026-12-02). A scheduled prompt that says `/clear` reaches the model as plain text and doesn't run ([scheduled tasks](https://code.claude.com/docs/en/scheduled-tasks.md)). No setting or hook starts an iteration afresh ([hooks](https://code.claude.com/docs/en/hooks.md)). `$CLAUDE_CODE_AUTO_COMPACT_WINDOW` sets the context size at which compaction starts, at least 100,000 tokens ([environment variables](https://code.claude.com/docs/en/env-vars.md)). The loop scripts set it to 200,000 tokens. The docs don't say whether `claude -p` reads it, so `loop-tokens` is how to check that it works. A compacted context is smaller, but it is still not a fresh start. If you still run `/loop`, restart the session every day, and wait for CI with one blocking `gh pr checks --watch`.

`uv run open-interpretability loop-tokens logs/loop` prints each session's requests and tokens, and the tokens per landed experiment and per merged issue.

`uv run open-interpretability trajectories ~/.claude/projects/<project>` reads the Claude Code transcripts of the sessions and their subagents. It prints one line per transcript, then the friction (#3258). The friction is the commands that fail most, the retries, the files that most transcripts read, and each tool's tokens and time. The API reports tokens per request, so a request with more than one tool call gives each call an equal part. In what it prints, the command replaces the home directory and the working directory, and it masks strings that look like tokens or keys. Commit only `--json` aggregates, for example to `docs/analyses/`, and never a raw transcript. It also joins each experiment session to its draw kind and to the record that it wrote under `wiki/experiments/` (`--wiki`). The draw kind comes from `Next experiment: <kind> on <slug>` or from the `explain --run` prompt. A subagent joins to its driver. Then it lists where sessions stray from their skill. A stray is a step of the draw that no call ran, a full read of `ev.json`, or a second read of a `SKILL.md`. It gives the record's path and not its verdict, because the mining looks at process failures, not at verdicts.

A session that ends on a model refusal or on a 401 or 403 is not tried again on the same harness (#15753). A refusal is `stop_reason == "refusal"` or policy-refusal text. The loop writes one line to `logs/loop/failures.jsonl`: time, kind, detail, harness and driver. The next session runs on the next installed harness of agy, codex, claude, with no idle wait. The loop stops when none is left. `open-interpretability ask` exits with 3 on the same failures and logs them next to its prompt.

## Pull requests

CI runs three required jobs on every PR. *Lint and tests* is in [labinacan-ci.yml](../.github/workflows/labinacan-ci.yml), with the other generic checks: mutation testing and accessibility. The record jobs are in [ci.yml](../.github/workflows/ci.yml) (#6630).

- **Lint and tests:** ruff, a 500-line limit on source and documentation files (tests, configuration, papers and generated data are exempt), and pytest, with CPU-only torch (`scripts/ci-install.sh`). Lint also limits each folder of the package to 25 files (`scripts/check_folder_size.py`). A baseline lists the folders that are over the limit, and it only shrinks. Lint also checks sibling-module import cycles across the package (`scripts/check_import_cycles.py`). Its baseline lists the current cycles, and it only shrinks. Lint also checks the JSON, JSONL and YAML files (`scripts/check_data_files.py`, with yamllint). On a pull request, the IFTTT lint (`scripts/ifttt_lint.py`) checks copies that must stay in sync. A block between `LINT.IfChange` and `LINT.ThenChange(<path>)` comments may change only when the named file changes too. `ALLOWED_MODELS` in `ci.yml` and `[tool.openinterpretability] models` are the first pair. A pull request that changes only `wiki/` (an experiment) runs the same code as `main`, so it skips this job (a skipped job counts as passing).
- **Experiment records:** `open-interpretability check`. On a pull request that changes only `wiki/`, the record and page rules read only the files it adds or changes (`--base-ref`). If it changes anything else, and on `main`, they read every file. Every experiment record (`wiki/experiments/<slug>/<id>.json`) must match the schema, have a verdict and sit at the path its neuron and id dictate. It must name only an earlier experiment on the same unit in `supersedes`, and have a page whose front matter matches it. Every page must have a record. New records must have `model_num_layers` and `model_mlp_width`, and `model_n_heads` on head records only. Generated indexes (`README.md`) must not be committed, existing records are write-once, and existing pages may only change in their Discussion section. The retired `audits/` directory must be empty. Today's code recomputes the status, gates and balanced accuracy of each record from its stored results, with no model (`openinterpretability/reproduction/verdict_regression.py`). For records judged under the current protocol, they must match. So a change to the gates that would change a verdict fails here. A change made on purpose bumps `PROTOCOL_VERSION`. The job restores the deploy's cache of published evidence blobs when it reads every file. A download that Hugging Face refuses with HTTP 429 waits and tries again for up to 10 minutes (#14877). When git can't read the evidence branches, the job tries up to 3 times, and the log shows git's error (#14767).
- **Nightly reproduction:** `open-interpretability reproduce --sample 20`, on `main`. It re-runs a rotating sample of all records, signed ones too, so a library upgrade that shifts activations is noticed. It starts no record after 140 minutes (`--time-budget`), and the records it didn't reach don't fail it. A failure opens an issue (docs/PROTOCOL.md §5).
- **Reproduce records:** `open-interpretability reproduce --base-ref origin/main`, on pull requests only. It re-runs every experiment and explanation record that the pull request adds or changes against the model commit it pins, on CPU. An explanation's means corpus is built again from the source that the record stores (#4793). It fails if any activation, result, gate or status differs from the record (docs/PROTOCOL.md §5). Pull requests without record changes skip it (a skipped job counts as passing). Each affected model runs in parallel on its own runner (`reproduce-model`), one run per model at a time across pull requests (#13472). A model with more than 60 changed records is split into shards of about 60 records each, up to 6. The shards run on separate runners (`reproduce --shard I/N`, `core/record_kinds.py` `shard_matrix`, #13618). So a pull request with hundreds of explanation records ends inside the job's 90-minute limit. An explanation record takes about 20 s on CPU, most of it the prompt-coverage measure. A newer push cancels the pull request's older run. Only models in the job's `ALLOWED_MODELS` are downloaded, and the weights are cached between runs. Expect a few minutes per record for Qwen2.5-0.5B. A record in bfloat16 or float16 is reproduced in float32, under wider rules (docs/PROTOCOL.md §5). Experiment and explanation records signed by a maintainer are skipped: run `open-interpretability sign wiki/experiments/<slug>/<id>.json` (or the explanation record's path) and commit the `.sig` file next to the record (#13618). The default key is `~/.ssh/openinterpretability_signing` (or `$OPENINTERPRETABILITY_SIGNING_KEY`, or `--key`): a key used only for signing, so it can be revoked without touching your logins. `verify`, `review` and `reevaluate` sign each new experiment automatically when that key exists and is listed in `.github/allowed_signers`. `explain --record`, `explain-family --record` and `fix record` sign their explanation, fix and patch records the same way, and print a note when there is no trusted key. A fix or a patch has no reproduction, so its signature is what vouches for its numbers. The fix page shows whether a fix is signed. So your own runs (including `make loop`) skip CI reproduction. Set `OPENINTERPRETABILITY_AUTO_SIGN=0` to turn this off. Only keys in `.github/allowed_signers` on `main` count. Add yours there first, in its own commit to `main`:

  ```bash
  ssh-keygen -t ed25519 -N "" -C "openinterpretability record signing" -f ~/.ssh/openinterpretability_signing
  echo "<github-user> valid-after=\"$(date -u +%Y%m%d)Z\",namespaces=\"openinterp-record\" $(cat ~/.ssh/openinterpretability_signing.pub)" >> .github/allowed_signers
  ```

A PR that only adds records that CI re-measures is squash-merged automatically once all three pass ([auto-merge.yml](../.github/workflows/auto-merge.yml)), fork PRs included. Those are files under `wiki/experiments/` and `wiki/explanations/` (`openinterpretability/core/record_kinds.py`). `[tool.labinacan] auto_merge_rule` in `pyproject.toml` names that file's `reproducible` function, and the workflow reads it from the base commit (#6992). CI reproduces those records. Other wiki records, such as circuits, are not reproduced, so someone else's PR that adds them waits for a maintainer. So is a PR that the maintainer opened from a branch of this repository, whatever it changes. Agents that use the maintainer's GitHub login open PRs as the maintainer, so their PRs merge this way too. Any other PR that changes anything else (code, workflows, `.github/allowed_signers`) waits for a maintainer.

Two more checks run on every pull request but aren't required. *Secret scan* runs gitleaks over the commits the PR adds (`.github/workflows/secret-scan.yml`, rules in `.gitleaks.toml`). Run it by hand to scan the whole history. Workflows pin each action to a full commit SHA, and Dependabot (`.github/dependabot.yml`) opens PRs that update the pins and `uv.lock`.

*Tests on macOS* runs the test suite on an Apple-silicon runner, in `labinacan-ci.yml` (#3183). It isn't required yet. Contributors run experiments on Macs, and float32 sums round differently there, so a test can pass on Linux and fail on a Mac.

### Float differences between platforms

These are the differences found so far. Each one sets how tight a test or a reproduce tolerance can be.

- **BLAS on the CPU.** Apple's Accelerate and Linux's OpenBLAS round float32 sums differently. A batched and a sequential pass of the same coverage differed by 1.2e-4 on a Mac and agreed on Linux (#8344). A test that compares two paths of one sum should run in float64.
- **Apple's GPU against the CPU.** An explanation record written on MPS didn't reproduce on CI's CPU. One unit's attribution was 7.77 on MPS and 8.12 on the CPU (#8340). Records that CI reproduces should be written on the CPU.
- **Large activations.** Qwen2.5's very large activations make MPS and CPU differ most. 293 of 413 Qwen2.5-0.5B → GPT-2 sister rows differ on the CPU, by up to 0.058 (#8285).

Run `make check` locally before pushing. The [PR template](../.github/pull_request_template.md) has a checklist for posting experiments.

### Signing commits and tags

Contributors can sign commits and tags with the same SSH key used for `open-interpretability sign` (#3174):

```bash
git config --global gpg.format ssh
git config --global user.signingkey ~/.ssh/openinterpretability_signing
git config --global commit.gpgsign true
git config --global tag.gpgsign true
```

Add `~/.ssh/openinterpretability_signing.pub` on GitHub under **Settings → SSH and GPG keys → New SSH key** with **Key type: Signing Key**. GitHub then marks your commits "Verified".

To check signed release tags in a clone, point Git at `.github/allowed_tag_signers`:

```bash
git config gpg.ssh.allowedSignersFile .github/allowed_tag_signers
git tag -v v<version>
```

Maintainer keys that sign release tags go in `.github/allowed_tag_signers` with `namespaces="git"`. That file is separate from `.github/allowed_signers`, so a tag-signing key can never vouch for an experiment record.

## Dead code

`make lint` runs vulture (`make vulture`), so an unused function, method, property or variable fails (#3164). Vulture can't see everything that uses a name. It misses Click commands and Pydantic validators, which decorators register. It also misses fields read from JSON, and names that only templates read. Those are kept in `vulture_whitelist.py`, under the reason for each.

When vulture flags a name, check these before you delete it:

- **Templates, skills, scripts and workflows.** Search the whole repository for the name, not only the package.
- **Public API.** Code that only tests use can still be API that a skill tells agents to call, such as `ActivationPatcher.resample_ablation`. Keep it, test it, and add it to the whitelist's API section.
- **Records and docs.** A CLI option or a schema field can still be in old records or in the docs. Delete it only after checking them.

Otherwise delete it. Don't add a name to the whitelist to keep code that nothing uses.

## Progress on long steps

A step that can run for minutes reports its progress, so a slow run doesn't look like a stuck one (#3142).

- **A loop over many items** counts them with `Progress` (`labinacan.progress`). It prints one line to stderr at most once a minute, with the count, the time so far and the time left. A step that ends within a minute prints nothing new. `OPENINTERPRETABILITY_PROGRESS_SECONDS` changes the interval.
- **The experiment loop** prints a `loop:` line at each stage of an iteration. The stages are the draw, the claim, each step, posting, the wait for checks and the merge. Each line goes to the console and to the iteration's log in `logs/`. The `RESULT` line that ends an iteration keeps its form.
- **A command that already prints a line per item**, such as `coverage`, needs nothing more.

## Layout

| Path | Purpose |
| --- | --- |
| `openinterpretability/core/schemas.py` | Strict Pydantic v2 models: `NeuronIdentifier` / `HeadIdentifier` / `FeatureIdentifier` (in `core/identifiers.py`), `HeadProfile` / `DictionaryProfile` (in `core/profiles.py`), `CounterfactualPair` / `LookaheadProfile` (in `core/analysis/claim_tests.py`), `CausalMetrics`, `NeuronAuditSubmission`, `VerificationVerdict`, `AuditRecord` |
| `openinterpretability/harness/hooks.py` | `NeuronHookRunner`: forward hooks on the MLP down-projection input (the neuron basis) for Llama/Qwen/Mistral/GPT-2/NeoX/OPT/Phi, pole isolation and corpus scanning |
| `openinterpretability/harness/scan.py` | The audit's corpus scan: windows, top examples, partners and confounds in one pass, over chunks of whole-layer activations |
| `openinterpretability/harness/layer_cache.py` | On-disk cache of those chunks per model, layer and corpus sample, which later scans and `open-interpretability activations` replay |
| `openinterpretability/harness/units.py` | What strength and ablation mean for each unit: a neuron pole, an attention head measured from its mean output, or a dictionary latent |
| `openinterpretability/harness/heads.py` | Head scan (mean output, top examples with peak attention, pattern scores) and head patching |
| `openinterpretability/harness/dictionaries.py` | Published transcoders/SAEs (presets, pinned weights, how each is read) |
| `openinterpretability/harness/sites.py` | Where a dictionary reads its input and writes its output: the hooks behind `dictionary_interventions` |
| `openinterpretability/harness/environment.py` | The device, dtype, model revision and library versions recorded with each run |
| `openinterpretability/harness/features.py` | Dictionary-latent scan (with the dictionary's fit) and latent patching |
| `openinterpretability/harness/patcher.py` | Denoising/noising activation patching and resample ablation per neuron pole, optionally freezing downstream MLPs |
| `openinterpretability/harness/attribution.py` | Attribution patching (Δactivation × gradient) for whole layers in one backward pass |
| `openinterpretability/harness/lookahead.py` | Pole-ablation KL profile and unembedding projection of the neuron's output direction |
| `openinterpretability/agents/` | `ProposerAgent` and `ReviewerAgent` (structured outputs from LiteLLM or any external LLM via prompt files), and deterministic `evaluate_submission` |
| `papers/` | Papers, one folder each: the write-up as `README.md`, its results and its media. The site publishes them as its Research section |
| `posts/` | Posts, one folder each, in the form of a paper with no fixed sections ([`posts.md`](posts.md)). The site publishes them as its Posts section |
| `openinterpretability/benchmarks/benchmark.py`, `benchmark/` | The explainer benchmark ([benchmark.md](benchmark.md)): freezing, sealing and scoring, and its frozen versions |
| `openinterpretability/builder/` | Jinja2 + Tailwind static site, `registry.parquet` export, DuckDB-computed leaderboards |
| `labinacan.sync.r2` | MD5/ETag delta sync to R2 with cache headers, from the `labinacan` package |

## labinacan and its template

The `labinacan` package holds the parts of this project that don't depend on its research. They are the site, papers, posts, literature pages, brand and R2 sync. It comes from [8W9aG/labinacan](https://github.com/8W9aG/labinacan) (#6736), and this project installs it from [PyPI](https://pypi.org/project/labinacan/) (#7003). `pyproject.toml` pins one exact version, so a change to labinacan reaches this project only as a version bump that a PR reviews. The project's values for it, such as its name and brand, are in `[tool.labinacan]` in `pyproject.toml`.

A fix to labinacan flows in three steps:

1. Open a PR to [8W9aG/labinacan](https://github.com/8W9aG/labinacan) with the fix and its test. That repo has its own CI, tests and mutation testing.
2. Release it there. Bump its version and date its `CHANGELOG.md`, then push a tag `v<version>`. The tag's workflow publishes the package to PyPI.
3. Bump the pin here, in `[project] dependencies` of `pyproject.toml`. Run `uv lock`, then `make check-all`, and open a PR with a changelog fragment that names the new version.

Do not edit the installed package in `.venv`. A change there is lost at the next `uv sync`, and no other project gets it.

A new project starts from [8W9aG/labinacan-template](https://github.com/8W9aG/labinacan-template), a copier template (#7002):

```bash
uvx copier copy --trust gh:8W9aG/labinacan-template my-project   # answer the questions
uvx copier update --trust                                        # later, in the project
```

The questions write the project's config and brand. A task then sets up its GitHub repository with `gh`. The template's README gives the steps.

## Static site and data

The site, served at [open-interpretability.com](https://open-interpretability.com/), is built from the wiki's experiment archive (`wiki/experiments/**/<id>.json`). That archive holds every experiment, including null and superseded results. Within each neuron, experiments are ordered by how conclusive their evidence is, in either direction (`openinterpretability/builder/registry/significance.py`). The site's search runs in the browser, with Pagefind for text and DuckDB-Wasm for SQL over `registry.parquet`.

```text
dist/
├── index.html                                   # totals, models, most conclusive results, verified, SQL console
├── models/<model>/index.html                    # layer coverage
├── models/<model>/L<layer>/index.html           # neurons studied in the layer
├── models/<model>/L<layer>/N<idx>.html          # every experiment (both poles), most conclusive first
├── data/registry.parquet            # one row per experiment; latest, max-age=3600
├── data/snapshots/registry-<sha>.parquet         # content-addressed, immutable
├── data/manifest.json
├── data/neuronpedia/v1/<model>/<source>/explanations/batch-0.jsonl.gz  # VERIFIED units, Neuronpedia's format
├── assets/site.css                  # written by `python -m openinterpretability.builder.css --site dist` (make css)
└── pagefind/                        # written by `python -m pagefind --site dist` (make search-index)
```

`data/neuronpedia/` holds the lead experiment of each VERIFIED unit in Neuronpedia's export layout, so a self-hosted Neuronpedia can import it (`openinterpretability/builder/export/neuronpedia_export.py`). A dictionary latent goes to the source Neuronpedia hosts it under, with the same index. A native neuron goes to `<layer>-openinterpretability-neurons`, with its pole. Only models that Neuronpedia knows are exported, today GPT-2 small. Each row links to its signed record and carries the data licence. Nothing is sent to Neuronpedia.

Cache policy: content-addressed files (`data/snapshots/*` and Pagefind shards) are served with `max-age=31536000, immutable`. Everything else, including HTML and `registry.parquet`, gets `max-age=3600`. Deploys upload assets before HTML, so a page never references an object that has not arrived yet.

**Querying the registry.** `open-interpretability query` searches `registry.parquet` without a clone (`openinterpretability/registry_query.py`, #3242). It filters by `--model`, `--layer`, `--kind`, `--status` (the unit's standing), `--text` (in the explanation, any case) and `--token` (an activating token). By default it returns each unit's newest experiment, and `--all` returns every one. It reads `dist/data/registry.parquet` after a local build, and otherwise the published file, by HTTP range requests:

```bash
open-interpretability query --model EleutherAI/pythia-70m --status VERIFIED --text colour
open-interpretability query --token " sky" --json
```

`open-interpretability mcp` serves the same search as a read-only MCP tool, `query_registry`, over stdio. It needs the `mcp` extra. To add it to Claude Code:

```bash
pip install 'open-interpretability[mcp]'
claude mcp add open-interpretability -- open-interpretability mcp
```

R2 credentials are read from `CF_ACCOUNT_ID`, `R2_ACCESS_KEY_ID` and `R2_SECRET_ACCESS_KEY`.

**Links.** `make lint` checks the relative links and anchors in hand-written Markdown on each PR. A weekly workflow, *Check links* (`.github/workflows/links.yml`), checks the rest (#3170):

- It builds the site as the deploy does, and checks every internal link and anchor in it with `scripts/check_site_links.py`. Run that after a local build: `uv run python scripts/check_site_links.py dist`.
- It checks the external links in the Markdown with [lychee](https://github.com/lycheeverse/lychee), set up in `lychee.toml`. A 403 or 429 counts as up, since many publishers refuse automated clients.

It runs on Mondays and by hand (`gh workflow run links.yml`), never per PR, so a flaky host doesn't block a merge. A failure opens an issue, *Link check failed*, or comments on the open one.

## Inputs in exchange/

`exchange/` is git-ignored working space. A paper, analysis or script that reads a file from it must cite a published copy, so that others can reproduce the result (issue #3255). The copies are on the public Hugging Face dataset [`sackfield/open-interpretability-exchange`](https://huggingface.co/datasets/sackfield/open-interpretability-exchange). `data/exchange-manifest.json` pins its revision and each file's SHA-256.

- `uv run python scripts/exchange.py fetch [dir …]` downloads the pinned files into `exchange/` and checks their hashes.
- Before a pull request that cites a new input merges, run `scripts/exchange.py stage`, then `upload`, and commit the manifest. `stage` writes the local home folder as `~`, so no published file holds a local path.
- `scripts/exchange.py check` runs in `make lint` and CI. It fails when a tracked file cites an `exchange/` folder that the manifest doesn't pin.
- Output-only names are left out of the check, as are working folders such as `bench/`, which holds the benchmark's private test probes (`OUTPUTS` in the script). Inputs kept back on purpose are listed in `UNPUBLISHED` with the reason. For example, pile-10k excerpts stay back because the Pile corpus is not published.

## Installing the package

To run the pipeline without a clone, install it from PyPI. The command is `open-interpretability`. Some commands need a clone of the registry: *Running outside a clone* below lists which.

```bash
pip install open-interpretability          # add [site] to build the site's search index
uvx open-interpretability --help
```

torch comes from PyPI by default. For a CUDA build, add PyTorch's index, for example `--extra-index-url https://download.pytorch.org/whl/cu128`. For a smaller CPU-only build, use `--extra-index-url https://download.pytorch.org/whl/cpu`.

## Running outside a clone

An install (`pip install open-interpretability`) reads the project's settings, `[tool.openinterpretability]` in `pyproject.toml`, from the copy that the wheel holds. A clone run from another directory reads the clone's. A `pyproject.toml` in the working directory counts only when it has that table (`planner._config`, #3693). So the models, scan windows and licences are the same everywhere.

The commands fall into three groups:

| Group | Commands |
| --- | --- |
| **Work anywhere.** They read no repository file. | `activations`, `benchmark score`, `benchmark seal`, `concepts`, `corpus`, `corpus-cache`, `costs`, `evidence load`, `evidence load-all`, `pause`, `probe-compare`, `provider …`, `resume`, `scan-cache`, `score`, `show`, `superpositions …`, `usage` |
| **Work anywhere once you name their files.** Their defaults are repository paths. A record goes to `--wiki-dir`, `wiki/` by default, so the directory where they run becomes a small registry of its own. | `audit`, `review`, `verify`, `reevaluate` and `explain` (`--wiki-dir`, `--corpus`). `pole-effects` (`--corpus`). `sign` and `signatures` (`--allowed-signers`, `--wiki-dir`). |
| **Need a clone.** They read or change the shared registry, its analyses, its site, or its git history. | `build`, `check`, `next`, `reproduce`, `wiki`, `stats`, `ledger`, `deploy`, `loop`, `loop-bug`, `evidence publish`, `evidence push`, `evidence verify`, `erratum draft`, `circuits …`, `crossref`, `aligned-latents`, `sisters`, `coverage`, `wiring-backfill`, `benchmark freeze`, `benchmark measure`, `n2g-baseline`, `neuronpedia-baseline`, `neuronpedia-review`, `patchscope-baseline` |

`tests/test_install_anywhere.py` checks the settings from another directory, and a smoke test runs commands of the first group there.

## Releases on PyPI

The package is `open-interpretability` on PyPI, and its command is `open-interpretability`. The Python import is `openinterpretability`. `.github/workflows/publish.yml` publishes the wheel and the sdist each time a GitHub release is published. The release skill publishes one for every version. Every release tag is signed with `git tag -s` and checked with `git tag -v` against `.github/allowed_tag_signers` (#3174). That file is separate from `.github/allowed_signers`, so a tag-signing key can never vouch for an experiment record. The job fails if the release's tag isn't `v` plus `openinterpretability.__version__`. It uploads with PyPI's trusted publishing, so no PyPI token is stored in the repository. PyPI trusts the repository `8W9aG/openinterpretability`, the workflow `publish.yml` and the GitHub environment `pypi`. That environment lets only `v*` tags deploy.

After pulling the rename, run `make install` once in each checkout. A plain `uv sync` loses the `openinterpretability` command with the old distribution.

## Deploy

[deploy.yml](../.github/workflows/deploy.yml) rebuilds `dist/` from `main` on every push to `main`, on each published GitHub release (#5196) and on manual dispatch. It also runs every 30 minutes, and deploys when `main` has moved since the last successful deploy. [auto-merge.yml](../.github/workflows/auto-merge.yml) turns auto-merge on with the workflow token, because GitHub refuses `LEDGER_TOKEN` for a merge (#14106). GitHub refuses auto-merge for a PR that can merge now, in *clean* or *unstable* status. Then the workflow merges the PR directly, with `--match-head-commit` (#12382). A merge by the workflow token starts no push workflow (issue #3989). So after a workflow-token merge, `auto-merge.yml` dispatches `deploy.yml` with `gh workflow run`: in the job that merges directly, and from a `workflow_run` job after GitHub's later auto-merge. A workflow token may start a `workflow_dispatch` run. The deploy's concurrency group queues the dispatches. The schedule stays as the fallback, because GitHub can skip scheduled runs for hours. Each deploy runs `make deploy-prepare`, then `make build`, then `open-interpretability deploy --delete`. This project's `deploy-prepare` publishes the evidence of merged records and runs `open-interpretability check` (`Makefile`). The workflow holds no value of this project, so the labinacan template ships the same file (#6992). It deploys on push because GitHub's scheduled workflows are best-effort: an hourly cron alone left the site hours behind. **An unchanged registry deploys as a no-op**, which takes four measures:

- **Deterministic build.** There are no build timestamps. The footer date and `manifest.json`'s `updated_at` come from the latest verdict, and every ordering is total. Unchanged records rebuild byte-for-byte, which a test enforces.
- **Content comparison.** Only files whose MD5 differs from the remote ETag are uploaded.
- **Derived index.** Pagefind's output is not byte-stable between runs because it orders filters from a hash map. `pagefind/` is therefore only synced when an HTML or data file actually changed.
- **Targeted purges.** When something does change, only the changed short-cache URLs are purged from Cloudflare's cache. Content-addressed files get new names, and `data/snapshots/` is never deleted.

Configure the workflow in the repo's GitHub settings:

| Name | Kind | Purpose |
| --- | --- | --- |
| `CF_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY` | secrets | R2 S3 API access |
| `R2_BUCKET` | variable | Bucket name. Without it, the deploy builds the site and stops |
| `CF_ZONE_ID`, `CF_API_TOKEN` | secrets (optional) | Cache purge for a custom domain. The token needs *Zone → Cache Purge* |
| `HF_TOKEN`, `HF_EVIDENCE_TOKEN` | secrets | Hugging Face: a read token for the downloads, and the dataset's write token for the evidence publish |
| `X_API_KEY`, `X_API_SECRET`, `X_ACCESS_TOKEN`, `X_ACCESS_SECRET` | secrets (optional) | Post to X, below. Without them, the step posts nothing |

The purge URLs start with `[project.urls] Homepage` in `pyproject.toml`, which the site's canonical URLs use too.

### Posts to X

After a deploy, `open-interpretability social post` posts each new published paper of `research/published.xml` and each new site post of `posts/posts.xml` to X (#4463, #5533). A preprint isn't in the papers feed, so a paper posts once, when it becomes published. A draft post isn't in the posts feed. VERIFIED units and literature reviews never post.

- **New means unseen.** The state keeps the id of each entry posted or seen, and the feeds it has seen. It is in the site's R2 bucket, at `.social/x.json`, and `deploy --delete` keeps it (`--bucket`, #8871). The Actions cache held it before. GitHub evicted that cache, and scoped it to the ref that saved it, so deploys found no state and never posted a new paper. A feed that the state hasn't seen records its entries and posts nothing, so adding a feed posts nothing old.
- **A missing state fails.** With no state in the bucket, the step posts nothing and fails, and `report-x` opens an issue. A run that recorded every entry as seen would never post the papers published since the state was lost. To start a state, dispatch the deploy with `seed`: it records every entry as seen, then posts only the `repost` ids (#8871).
- **Limits.** At most 15 posts go out in 24 hours, under the free tier's lower published limit. The rest posts on a later run.
- **Screened.** Each post passes the same personal-data screen as the site's pages.
- **The head figure.** A post carries its paper's or post's head figure: the video when the figure animates, else the image (#5534). `scripts/social_images.py` draws them from the SVG into `media/social.png` and `media/social.mp4`, and the feeds link them. A failed upload posts the text alone and prints why.
- **Never fails the deploy.** The step has `continue-on-error`.

`--dry-run` prints the posts and changes no state. `--preview N` prints the posts of the newest N entries of each feed.

**Post an entry again.** A seed records every entry as seen, so an entry that was already in the feeds then never posts. `--repost <id>` posts it once. The id is the entry's URL in the feed. On CI, dispatch the deploy with the ids, separated by spaces (#5527):

```bash
gh workflow run deploy.yml -f repost="https://open-interpretability.com/research/<slug>/index.html"
```

With no state in the bucket, add `-f seed=true`, so one run starts the state and posts the reposts.
