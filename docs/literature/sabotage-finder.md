# sabotage-finder

## Citation

shade-familiar, [sabotage-finder](https://github.com/shade-familiar/sabotage-finder/tree/363a8eb8f6605d5a3af7e7484f86f72dcaf329ac), GitHub software, MIT license.
Issue #15944 dates the source to 24 December 2026. I reviewed commit `363a8eb` from 25 December UTC.
I found no affiliation, funding statement, research venue or link to evaluation data.

## Status

**Not applicable.** A commit can name the agent that saved an experiment without naming the model that wrote its probes.

## Read

On 28 December 2026 a model subagent read the full README, skill, provenance guide, `start.py`, `scan.py` and `ab_eval.py` as text.
No section came from a summary. I did not run the tools or inspect the full test suite.

## Summary

**Claim.** An agent can miss or defend shortcuts in its own work. The author recommends a second model family to check the work against the original request.

**Method.** The scanner looks for clues such as a fallback that supplies random data after an error.
It uses Git history to attribute lines. A reviewer then checks whether the user approved the change and whether the reported run supports the result.
For a prompt change, the author can pair outputs by case ID and hide which version produced each output.
The sign test compares wins with losses under equal odds and drops ties.

**Findings.** The README and scripts describe the scope of the checks.

| Setting | What the tool reports or does |
| --- | --- |
| README classification | 11 classes include fabricated results, shortcuts and deleted work. |
| Default scan with Git | The scanner checks line authorship for up to 120 findings and summarizes 200 recent commits. |
| Paired output check | The default seed for the order of the two outputs is 42. |

## Where the claims go beyond the evidence

**A warning can pass CI.** When the auditor matches a named family, `start.py` can print `STOP` and still return zero.
The skill allows a disclosed exception. The scanner's `--fail-on` checks severity. Neither exit code proves that another family reviewed the work.

**Approval needs a source check.** In diff mode the scanner reads exceptions from the base revision.
This stops a new exception in the patch from hiding its own finding. The scanner does not check whether the named person gave permission.

**The benefit remains unknown.** The author warns that a clean scan cannot establish a result.
I found no trial that gave the same patches to both kinds of reviewer and measured missed shortcuts and false alarms.
The paired test concerns output quality. It gives no estimate of that difference in detection rates.

## Use in this repo

**One commit can contain both roles.** In `scripts/experiment-loop.sh` a Codex session can send the review to a separate provider.
The agent that commits the record can still appear on every line. Git attribution would lose the distinction between the two calls.

**We compare model names.** In `openinterpretability/agents/reviewer.py`, the reviewer calls `same_agent` from `core/agent_names.py`.
For example, `external/deepseek-flash[1m]` and `deepseek-flash` count as one model.
Two distinct models in one family can count as independent here.
Since version 0.4, the [protocol](../PROTOCOL.md) records a same-model review as `independent_review = false` and permits it by default.

**Access matters separately.** A different model could still see probe activations before it chose the probes.
Our Claude Code hook in `openinterpretability/core/isolation.py` restricts access to experiment files during review.
Keep that check and the recorded model names. The scanner gives no basis for a new verdict or pull request gate.
