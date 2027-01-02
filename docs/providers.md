# Running experiments with other model providers

An experiment loop has two kinds of model. The **driver** runs the Claude Code session that plans, audits and lands each experiment. The **proposer and reviewer** write the hypothesis and the probes. This page shows how to drive a loop with a model from a provider other than Anthropic (issue #3245).

## Profiles

`openinterpretability/data/providers.toml` holds one profile per provider. A profile gives the provider's base URL, its model names and any environment that it needs. It also says where its API key lives. A profile never holds the key itself.

```bash
uv run open-interpretability provider list     # each profile, its model, and whether its key is set
```

| Profile | Driver model | How Claude Code reaches it | Key |
| --- | --- | --- | --- |
| `anthropic` | `claude-haiku-5-5` | directly | `ANTHROPIC_API_KEY`, or Claude Code's own login |
| `haiku` | `claude-haiku-5-5` | directly, in a Claude Code session. Not in the default pair since #15751 | `ANTHROPIC_API_KEY`, or Claude Code's own login |
| `sonnet` | `claude-sonnet-5-5` | directly, at `https://api.anthropic.com`, so plain calls work too | `ANTHROPIC_API_KEY` |
| `deepseek` | `deepseek-flash[1m]` | DeepSeek's Anthropic-compatible API | `DEEPSEEK_API_KEY` |
| `zai` | `glm-5.3-flash[1m]` | Z.ai's Anthropic-compatible API | `ZAI_API_KEY` |
| `gemini` | `gemini/gemini-3.8-flash` | a LiteLLM proxy on port 4000 | `GEMINI_API_KEY` |
| `grok` | Grok, through the proxy | a LiteLLM proxy on port 4001 | `XAI_API_KEY` |

## API keys

Put each key in its environment variable, or in the macOS keychain:

```bash
security add-generic-password -s openinterpretability-deepseek -a "$USER" -w   # asks for the key
```

The keychain entry names are in the profiles (`key_keychain`). The key is read from the environment variable first, then from `.env`, then from the keychain (#8421). The `.env` step reads the current folder's file, then the main checkout's. So a loop, which runs in its own worktree, finds a key in the main checkout's `.env`. `open-interpretability provider exec` puts it only in the environment of the command that it runs. Nothing prints it or writes it to a file.

## The default pair

A loop with no option that names an agent chooses its proposer and reviewer from the keys that it finds (#10128):

```bash
uv run open-interpretability loop            # prints the pair and why, then runs it
uv run open-interpretability provider pair   # prints the pair only
```

- **Proposer:** the first profile of `PROPOSERS` that has a key, DeepSeek then Z.ai. It also mock-reviews each draft.
- **Reviewer:** the first profile of `REVIEWERS` that has a key and another model than the proposer's, Z.ai then DeepSeek. Haiku took Muse's place before Meta deprecated Muse (#13183). It left the pair in #15751, when Claude Code and the Anthropic API stopped working on ML research projects.
- **Judge:** Jev, when a TypeSafe key is found. Otherwise give `--judge-model`.

Both lists are in `openinterpretability/sessions/default_agents.py`, with the evidence for their order. A profile with `key_required = false`, such as `haiku`, counts as having a key, because Claude Code then uses its own login. It has no endpoint of its own, so its reviews run in a Claude Code session, not with a direct call. With one key, that provider does both, and the loop says that the review is not independent. With no key, the loop stops and names the variables to set. An option always wins: `--ask`, `--provider`, or `--proposer` and `--reviewer` turn the choice off. `--batch` can't run this pair, so it still needs its models named.

`scripts/experiment-loop.sh` uses the same pair. It keeps its driving Claude session when an option names an agent or needs that session (`--driver`, `--harness`, `--max-turns`, `--budget` or `--daily-budget`). It also keeps it when no key or no judge is found.

## Drive a loop

```bash
scripts/experiment-loop.sh --provider deepseek --proposer external/deepseek-flash --reviewer-provider zai
scripts/experiment-loop.sh --provider zai --proposer external/glm-5.3-flash --reviewer-provider deepseek
```

`--provider` sets the driver to the profile's model, so the script passes `--model` once. `--driver` still overrides it. Under a provider, every subagent of the session runs on that provider's model, whatever name the agent file gives. So `external/claude-…` there would be answered by the provider's model and recorded as Claude.

For an independent reviewer, give `--reviewer-provider <name>` (#8425). The driver then runs `open-interpretability ask --provider <name> --agent neuron-reviewer <prompt>`. That is a headless Claude Code session under the other provider, which answers the review prompt with the `neuron-reviewer` agent. The record names the reviewer `external/<that provider's model>`. No LiteLLM model or extra API key is needed.

Each experiment's log ends with a `driver:` line that names the provider and its model. The session file (`.json`) gets a `driver` field. Claude Code prices every model as if it were an Anthropic one. So for any other provider, the loop keeps that figure as `claude_code_cost_usd`, and `open-interpretability costs` counts the session as unpriced.

`open-interpretability loop`, which runs with no Claude Code session, takes the same profiles. There, `--provider` gives the proposer and the reviewer from the profile's LiteLLM model (`litellm_model`):

```bash
uv run open-interpretability loop --provider deepseek --reviewer anthropic/claude-sonnet-5-5
```

## Issue loop

`scripts/issue-loop.sh` selects the first available CLI in this order (#15749).

1. DeepSeek (dsh), during off-peak hours with a key.
2. Antigravity (Gemini), from `AGY_BIN` or `agy`.
3. Codex (ChatGPT), from `CODEX_BIN` or `codex`, if Codex already trusts the repository.
4. Claude Code, from `CLAUDE_BIN` or `claude`.

The loop checks installation and Codex trust at startup. After a refusal or authentication failure, AGY and Codex can fall back to the next installed CLI. A dsh failure stops the loop. AGY and Codex use their own default models. Pass `--harness`, `--provider` or `--driver` to skip selection. A driver alone uses Claude Code. To select a Codex model, give both `--harness codex` and `--driver <model>`.

## DeepSeek Harness

Run `make install`. It installs [dsh](https://github.com/deepseek-ai/deepseek-harness) and Node 24 under `.venv/dsh` if dsh is missing. It needs `curl`, but no Node or npm. It ends with a list of the four harnesses, and the install command of each missing one. Use `INSTALL_DSH=0 make install` to skip it. Set `DSH_BIN` to select another binary.

The loop checks `DEEPSEEK_API_KEY` in the environment, the worktree's `.env`, the main checkout's `.env`, then the macOS keychain. It checks [DeepSeek prices](https://api-docs.deepseek.com/quick_start/pricing/) at startup. Peak hours are 01:00–04:00 and 06:00–10:00 UTC on weekdays. The price table treats Chinese public holidays on weekdays as ordinary weekdays.

```bash
scripts/issue-loop.sh --harness dsh
scripts/experiment-loop.sh --harness dsh --reviewer openai/gpt-5
```

During the discount, dsh can propose for the default DeepSeek pair and keep its independent reviewer. You can also supply a reviewer. With one, it uses the same CLI order as the issue loop. A dsh experiment needs a different model family through `--reviewer` or `--reviewer-provider`. The session cannot review its own proposals.

Use only a trusted checkout. The headless session has full access and runs tools without confirmation. It marks records with `dsh-loop`. The default model is `deepseek-flash`. Use `--driver deepseek-v4-pro` with `--harness dsh` to select Pro. Each step uses the rate at its start. The driver charge goes in `.costs.jsonl` once. A missing usage sample leaves the charge unknown.

## Antigravity

`--harness agy` runs each loop session with Google's Antigravity CLI in place of Claude Code (#8430):

```bash
scripts/experiment-loop.sh --harness agy
scripts/issue-loop.sh --harness agy
```

- **Install and log in** to `agy` once, interactively. `$AGY_BIN` names another binary. `--driver <slug>` picks a model (`agy models`). Without it, `agy` uses its own default.
- **Skills and agents.** `agy` reads skills from `.agents/skills`, a link to `.claude/skills`. It reads custom subagents from `.agents/agents`, which `scripts/antigravity_agents.py` writes from `.claude/agents`. Run that script after you change an agent, or a test fails. `agy agents` does not list workspace subagents on the command line, but live sessions load `.agents/agents/*.md` into `invoke_subagent` (#8431).
- **Permissions.** Each session approves every tool call (`--dangerously-skip-permissions`), as the maintainer decided.
- **Reviews.** `.agents/hooks.json` runs `openinterpretability/core/isolation.py --antigravity` on `PreToolUse` and denies blocked paths or shell tools for `neuron-reviewer` and `answer-reviewer`, even under `--dangerously-skip-permissions` (#8431). Records are marked `agent_product: antigravity-loop` (`docs/PROTOCOL.md`).
- **Output.** The loop prints each step as for Claude Code. It writes the session's result in the same fields, so `costs` and `loop-tokens` work. Antigravity reports no cost, so budgets don't count these sessions.

## Codex CLI

`--harness codex` runs each loop session with OpenAI's [Codex CLI](https://github.com/openai/codex) in place of Claude Code (#9621). The Codex session drives each experiment and proposes. A model from another provider reviews, outside the session.

**Prerequisites.** Install Git, Python 3.11+, uv and the GitHub CLI as the README says, and run `gh auth login`. Install the Codex CLI (`npm i -g @openai/codex` with Node 18 or later, `brew install codex`, or a release binary), and run `codex login` once. `$CODEX_BIN` names another binary. Set the reviewer's API key, for example `DEEPSEEK_API_KEY` ([API keys](#api-keys)). Claude Code is not needed.

**Run it** from a fresh clone:

```bash
gh repo fork 8W9aG/openinterpretability --clone
cd openinterpretability
codex exec --trust "Reply OK."
scripts/experiment-loop.sh --harness codex --proposer external/<the Codex model> --reviewer deepseek/deepseek-flash
```

- `codex exec --trust` saves your trust for this clone in `~/.codex/config.toml`. Codex ignores `.codex/agents` in a folder that it does not trust, so the loop refuses to start without it. Run it once per clone. The loop's worktree takes its trust from the clone.
- `--proposer external/<the Codex model>` makes the Codex session answer each proposer prompt with its `neuron-proposer` subagent. Give the model that Codex runs, for example the one that `--driver` names. Without `--driver`, Codex uses its own default model.
- `--reviewer` takes any LiteLLM model that is not OpenAI's. `verify` then calls it directly with the review prompt alone, so the reviewer sees no records and no activations. The loop warns about an `openai/` reviewer. `--reviewer-provider <name>` also works, but it runs the review in a Claude Code session.
- The loop refuses an `external/` reviewer without `--reviewer-provider`. A Codex `PreToolUse` hook does not say which subagent made a call, so the Codex session can't isolate a reviewer subagent (`docs/PROTOCOL.md`).
- `scripts/issue-loop.sh --harness codex` works issues the same way.

**Stop it.** Press Ctrl+C once to stop after the current session, or twice to stop at once. From another terminal, run `scripts/experiment-loop.sh --stop`. `--max N` stops after N experiments. The stop file stops every loop on the machine (`scripts/experiment-loop.sh --help`).

- **Skills and agents.** Codex reads skills from `.agents/skills`, a link to `.claude/skills`. It reads custom agents from `.codex/agents/*.toml`, which `scripts/codex_agents.py` writes from `.claude/agents`, without the two reviewers. Run that script after you change an agent, or a test fails. The agents take the session's model.
- **Permissions.** Each session runs with `--dangerously-bypass-approvals-and-sandbox`, as an `agy` session approves every tool call. The session needs the network for `gh` and `git push`. Codex can't limit one subagent's tools, so the judge's rules hold by instruction only. Give `--judge <model>` for a judge outside the session.
- **Output.** The loop prints each step as for Claude Code, and writes the session's result in the same fields, so `costs` and `loop-tokens` work. Codex reports no cost, so budgets don't count these sessions. Records are marked `agent_product: codex-loop`.
- **Not yet verified.** No one has run a complete experiment through this path from a fresh clone yet (#9621).

## Provider notes

- **DeepSeek.** Claude Code's tool search causes a 422 error on `tool_definition`, so the profile sets `ENABLE_TOOL_SEARCH=false`. The context limit is 1M tokens, and a session can pass it. So the profile compacts at 800,000 tokens (`CLAUDE_CODE_AUTO_COMPACT_WINDOW`).
- **Z.ai GLM.** The profile also compacts at 800,000 tokens, below the 1M context.
- **Gemini and Grok.** They have no Anthropic-compatible API, so Claude Code talks to a local [LiteLLM](https://docs.litellm.ai/) proxy. `provider exec` starts the proxy when nothing listens on its port. It needs `litellm[proxy]` installed and a config file at the path in the profile (`~/.litellm-gemini.yaml` or `~/.litellm-grok.yaml`). The proxy reads the key from its environment variable.

A Gemini proxy config:

```yaml
model_list:
  - model_name: gemini/gemini-3.8-flash
    litellm_params:
      model: gemini/gemini-3.8-flash
      api_key: os.environ/GEMINI_API_KEY
```

Claude Code accepts only model names that it knows. So the Grok config maps an Anthropic model name to the Grok model:

```yaml
model_list:
  - model_name: claude-3-5-sonnet-20241022
    litellm_params:
      model: xai/<your Grok model>
      api_key: os.environ/XAI_API_KEY
```

## Add a provider

Add a table to `openinterpretability/data/providers.toml`, with the fields its header lists. Then add a row to the table above, and run `uv run pytest tests/test_providers.py`.
