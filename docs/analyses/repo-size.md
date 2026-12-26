# Repository size

Measured on 2026-11-14 for issue #3254, with `scripts/repo_size.py`. CI runs the script on every push and pull request, in the *Experiment records* job. It warns past the budget in `[tool.openinterpretability.size_budget]` in `pyproject.toml`, and it never fails the job.

The question: how fast does the repository grow, what makes it grow, and where should records live in the long term?

## Size today

| Measure | Value |
| --- | --- |
| Tracked files, all | 635 MB in 8,739 files |
| Tracked in `wiki/` | 595 MB in 8,045 files |
| `.git` packed, which is what a clone downloads | 226 MB |
| Budget (`tracked_mb`, `files`) | 1,000 MB, 20,000 files |

The records are JSON, which compresses about 3 to 1. So a clone costs about a third of the tracked size.

## Growth

Tracked size of `wiki/`, from the repository's history:

| Date | Files | MB |
| --- | --- | --- |
| 2026-10-20 | 153 | 10 |
| 2026-10-31 | 3,954 | 250 |
| 2026-11-07 | 6,174 | 424 |
| 2026-11-14 | 8,045 | 594 |

That is about 170 MB and 1,900 files a week, at today's rate of experiments. At that rate the tracked size passes 1,000 MB in about two weeks. The packed size grows by about a third as much, and passes 1,000 MB in about three months.

## What grows

`wiki/` is 541 MB of JSON records (3,090 files), 52 MB of Markdown pages (2,628) and 2,327 small signatures. In a random sample of 200 records, the mean record is 237 KB:

| Field | Share of a record |
| --- | --- |
| `submission.top_examples` | 50% |
| `verdict.explanation_scores` (the scored windows) | 20% |
| `submission.confounds` | 9% |
| `submission.opposite_pole` | 6% |
| `verdict.adversarial_test_results` | 5% |
| Everything else | 10% |

So the per-token evidence makes up most of the size: the top examples and the scored windows. The verdict itself is small.

## Where records could live

The maintainer chose the second option on 2026-11-14 (#3254). Each option below can keep the records write-once and checkable, at different costs.

- **Stay in this repository.** It needs no change, and `open-interpretability check` reads the files directly. Every clone and every agent worktree pays the full history, and the cost grows without limit. CI's write-once check needs the history, so CI can't use a shallow clone.
- **Move the bulky evidence out, and keep the verdicts.** Records keep their verdict, metrics and hashes. The top examples and scored windows go to a content-addressed store by SHA-256, such as a Hugging Face dataset or release assets. About 70% of each record would leave the repository. `open-interpretability check`, `reproduce` and the site would fetch evidence by its hash.
- **A Hugging Face dataset for the records.** Parquet export plus the signed JSON, versioned by the dataset's own history. The repository keeps only pages and code. Records then live outside pull requests, so the write-once check needs a different mechanism.
- **Git LFS.** It is a small change for contributors. But GitHub's LFS storage and bandwidth are metered, and every CI checkout would use bandwidth.

## The evidence store

Phase 1 shipped the format (`openinterpretability/core/records/evidence.py`). In the newest 400 records, `verdict.explanation_scores` is 31% of a record and `submission.top_examples` 28%. A slim record replaces each of the two fields with `{"evidence_sha256": "<hash>"}`. The hash is of a blob that holds the field's exact JSON. Loading a record resolves the references, so every reader sees the whole record. A record's signature covers its hashes, and each hash covers its blob. Blobs live in `~/.cache/openinterpretability/evidence/` and in the public dataset `sackfield/open-interpretability-evidence`, by path `<sha[:2]>/<sha>.json`. Records are written slim only with `OPENINTERPRETABILITY_OFFLOAD_EVIDENCE=1`. Records already in the repository stay whole, because they are write-once.

Phase 2 carries the blobs to the dataset. The maintainer chose CI uploads. The blobs must not ride on the pull request's own branch, because the squash merge would put them into `main`'s history. So `open-interpretability evidence push` commits them as one commit with no parent, and pushes it to `evidence/<branch>`. CI's *Experiment records* job fetches that branch and runs `evidence load`. Then `evidence verify` checks that every record the pull request adds resolves, with the right hashes. That job holds no write token, because it runs the pull request's code. After the merge, the deploy on `main` runs `evidence publish`. It uploads the blobs that `main`'s records need and the dataset lacks, with the `HF_EVIDENCE_TOKEN` secret, a write token kept apart from the read-only `HF_TOKEN`. So no blob of a pull request that never merges reaches the dataset (2026-11-15). The reproduce job loads the same blobs. A workflow deletes the evidence branch when the pull request closes, and after a merge only once every blob is on the dataset. Phase 3 turned it on. New records are slim unless `OPENINTERPRETABILITY_OFFLOAD_EVIDENCE=0`, and each draw's post step (`open-interpretability next --steps`) runs `evidence push` before `git push`. The site build caches the blobs it fetches.

## Limits

- **The growth rate is today's.** It follows how many experiments run, which changes with loops and models.
- **Sizes are of files at `HEAD`, plus the packed history.** Deleted or rewritten files still cost space in the history. Records are write-once, so there are few of them.
