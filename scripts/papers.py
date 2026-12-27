"""Each paper's status and citation file, checked in lint (issue #3150).

A paper is a **preprint** while work on it is left, and it says which issues hold it
open. It is **published** when no work is left. After that its text and results don't
change. Later corrections go in a ``## Addenda`` section at the end. Each paper has a
``CITATION.cff`` (CFF 1.2.0) whose ``version`` agrees with its status line. A published
paper's file holds the SHA-256 of its text above the addenda and of its results files.
A change to them then fails the check.

A preprint's line must name only open issues (#5395). ``check --closing`` takes the issues a
pull request closes, and fails if a line still names one. ``check --online`` asks GitHub for
the state of every issue on every line, and fails on a closed one. Plain ``check`` stays
offline, for ``make lint``. With no ``--closing``, it reads the issues that the branch closes
from git: its new changelog fragments and its ``Closes #N`` lines (``paper_closing``, #6469).

    uv run python scripts/papers.py check
    uv run python scripts/papers.py check --closing 4250,5394   # CI on a PR (#5395)
    uv run python scripts/papers.py check --online              # the nightly run (#5395)
    uv run python scripts/papers.py new <slug> --work "#N (what is left)"
    uv run python scripts/papers.py publish <slug>

A published paper goes to the alphaXiv AI Track (#5259). alphaXiv has no upload API, so
Muse (``docs/muse.md``) makes the upload from the project account. ``submit --issue`` opens
the issue, labelled ``muse``, that asks it to. ``submit``
writes the package: the PDF that ``make build`` prints, and ``submission.md`` with each field
of the form. After the upload, ``alphaxiv`` records the paper's URL in its ``CITATION.cff``,
outside the frozen hash.

    make build && uv run python scripts/papers.py submit <slug>
    uv run python scripts/papers.py submit <slug> --issue   # the issue for Muse (label muse)
    uv run python scripts/papers.py alphaxiv <slug> https://www.alphaxiv.org/abs/<id>
"""

from __future__ import annotations

import argparse
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # the paper_* modules beside it

import paper_captions  # noqa: E402
import paper_closing  # noqa: E402
import paper_defined_terms  # noqa: E402
import paper_numbers  # noqa: E402
import paper_terms  # noqa: E402
import paper_threads  # noqa: E402
from labinacan.site.alphaxiv import ALPHAXIV, ALPHAXIV_URL, cited_alphaxiv  # noqa: E402
from labinacan.site.research import _ENTRY, STATUS, paper_status  # noqa: E402
from paper_abstract import ABSTRACT_WORDS, abstract_words  # noqa: E402
from paper_muse import muse_posted  # noqa: E402
from papers_helpers import (  # noqa: E402, F401
    AI_TRACK,
    CATEGORIES,
    DATASET,
    DISCLOSURE,
    GROUP,
    LICENCE,
    REPO,
    ROOT,
    SITE,
    SPDX_LICENCE,
    _published,
    authors,
    citation,
    frozen_hash,
    submission,
    title,
    version,
    write_citation,
)

PAPERS = ROOT / "papers"
PREPRINT = "preprint"
PUBLISHED = "1.0"
DIST = ROOT / "dist"  # where make build writes the site, with each paper's PDF
SUBMISSIONS = ROOT / "build" / "alphaxiv"  # the packages that submit writes
MUSE_LABELS = ("muse", "area: housekeeping")  # Muse posts it; next_issue.py never takes it


def entries(papers: Path = PAPERS) -> list[tuple[str, str]]:
    """Each listed paper's (date, slug), from ``papers/README.md``.

    Args:
        papers: Directory holding the papers and ``README.md``.
    """
    return [(d, s) for d, s in _ENTRY.findall((papers / "README.md").read_text(encoding="utf-8"))]


def problems(folder: Path, date: str) -> list[str]:
    """What is wrong with one paper's status and citation file, if anything.

    Args:
        folder: Paper directory to validate.
        date: Expected release date string from ``papers/README.md``.
    """
    text = (folder / "README.md").read_text(encoding="utf-8")
    status, path = paper_status(text), folder / "CITATION.cff"
    if status is None:
        return ["no status line under the abstract (**Status:** Preprint. Work left: #N …)"]
    if status.preprint and not status.issues:
        return ["a preprint must name the issues that hold it open"]
    words = abstract_words(text)
    if status.preprint and words > ABSTRACT_WORDS:  # a published paper is frozen
        return [f"the abstract has {words} words, over the cap of {ABSTRACT_WORDS} (write-paper)"]
    if status.preprint:  # a published paper is frozen
        captions = paper_captions.problems(folder)
        if captions:
            return captions
    if not path.exists():
        return ["no CITATION.cff (scripts/papers.py new)"]
    cff = yaml.safe_load(path.read_text(encoding="utf-8"))
    want = citation(folder, date, PREPRINT if status.preprint else PUBLISHED)
    wrong = [key for key in want if cff.get(key) != want[key]]  # each key of the scaffold (#9006)
    out = [f"CITATION.cff {key} is {cff.get(key)!r}, not {want[key]!r}" for key in wrong]
    if not status.preprint:
        stored = [i.get("value") for i in cff.get("identifiers", []) if i.get("type") == "other"]
        if stored != [frozen_hash(folder)]:
            out.append("the published text or results changed: add an addendum instead")
        out += paper_threads.problems(folder)  # it would post as one post (#7505)
    url = cited_alphaxiv(folder)
    if url and status.preprint:
        out.append("a preprint has an alphaXiv URL: only a published paper goes there")
    if url and not ALPHAXIV_URL.fullmatch(url):
        out.append(f"the alphaXiv URL {url!r} is not https://www.alphaxiv.org/abs/<id>")
    return out


def check(papers: Path = PAPERS) -> list[str]:
    """Every problem of every listed paper, each as ``<slug>: <problem>``.

    The project's own terms in a preprint count too (``scripts/paper_terms.py``, #6851). So
    do the breaks of its defined-terms list (``scripts/paper_defined_terms.py``, #15506).

    Args:
        papers: Directory holding the papers and ``README.md``.
    """
    listed = entries(papers)
    out = [f"{slug}: {p}" for date, slug in listed for p in problems(papers / slug, date)]
    slugs = [slug for _, slug in listed]
    return out + paper_terms.problems(papers, slugs) + paper_defined_terms.problems(papers, slugs)


def number_findings(papers: Path = PAPERS) -> list[str]:
    """Abstract numbers missing from the body and keyed value conflicts (#15507, #15518).

    This is a report, not a gate: a number from ``results.jsonl`` or a shared table label
    across two models may be right (#15507, #15518).

    Args:
        papers: Directory holding the papers and ``README.md``.
    """
    out = []
    for _, slug in entries(papers):
        text = (papers / slug / "README.md").read_text(encoding="utf-8")
        status = paper_status(text)
        if status is not None and status.preprint:  # a published paper is frozen
            out += [f"{slug}: {p}" for p in paper_numbers.problems(text)]
    return out


def work_left(papers: Path = PAPERS) -> dict[str, tuple[int, ...]]:
    """Each preprint's issues of work left, by slug. A bracketed issue is a citation.

    Args:
        papers: Directory holding the papers and ``README.md``.
    """
    out = {}
    for _, slug in entries(papers):
        status = paper_status((papers / slug / "README.md").read_text(encoding="utf-8"))
        if status is not None and status.preprint:
            out[slug] = status.issues
    return out


FIX = "remove it from the status line, or run scripts/papers.py publish {slug} if no work is left"


def named(issues: set[int], papers: Path = PAPERS) -> list[str]:
    """A problem for each status line that names one of ``issues`` as work left.

    Args:
        issues: Issue numbers that are closed or close in the current pull request.
        papers: Directory holding the papers and ``README.md``.
    """
    return [f"{slug}: #{n} is closed, or closes in this PR, but the line names it: "
            f"{FIX.format(slug=slug)}"
            for slug, left in work_left(papers).items() for n in left if n in issues]  # fmt: skip


def closed(numbers: set[int]) -> set[int]:
    """Which of ``numbers`` are closed on GitHub.

    Args:
        numbers: GitHub issue numbers to check.
    """
    import json
    import subprocess

    out = set()
    for n in sorted(numbers):
        view = subprocess.run(["gh", "issue", "view", str(n), "--repo", REPO, "--json", "state"],
                              capture_output=True, text=True, check=True)  # fmt: skip
        if json.loads(view.stdout)["state"] == "CLOSED":
            out.add(n)
    return out


def new(slug: str, work: str, papers: Path = PAPERS) -> None:
    """Give a paper its preprint status line, under the abstract, and its citation file.

    Args:
        slug: Folder name of the paper.
        work: Text describing open issues that hold the preprint open.
        papers: Directory holding the papers and ``README.md``.
    """
    folder = papers / slug
    text = (folder / "README.md").read_text(encoding="utf-8")
    if paper_status(text) is None:
        head, _, rest = text.partition("\n\n")  # the title
        abstract, _, body = rest.partition("\n\n")
        line = f"**Status:** Preprint. Work left: {work}"
        (folder / "README.md").write_text(f"{head}\n\n{abstract}\n\n{line}\n\n{body}")
    date = dict((s, d) for d, s in entries(papers))[slug]
    write_citation(folder, citation(folder, date, PREPRINT))


def publish(slug: str, papers: Path = PAPERS, today: str | None = None) -> None:
    """Publish a paper: its status line says so, and its citation file holds the hash.

    Args:
        slug: Folder name of the paper.
        papers: Directory holding the papers and ``README.md``.
        today: Publication date in ``YYYY-MM-DD`` format, or None for today's UTC date.
    """
    folder = papers / slug
    today = today or datetime.now(UTC).strftime("%Y-%m-%d")
    readme = folder / "README.md"
    line = f"**Status:** Published {today}. Changes since are in the addenda at the end."
    readme.write_text(STATUS.sub(line, readme.read_text(encoding="utf-8"), count=1))
    date = dict((s, d) for d, s in entries(papers))[slug]
    write_citation(folder, citation(folder, date, PUBLISHED, frozen_hash(folder)))


def submit(slug: str, papers: Path = PAPERS, dist: Path = DIST, out: Path = SUBMISSIONS) -> Path:
    """Write the upload package of a published paper: its PDF and ``submission.md``.

    Args:
        slug: The paper's folder name.
        papers: The folder that holds the papers.
        dist: The built site, which holds ``research/<slug>/paper.pdf``.
        out: The folder that gets one package folder for each paper.

    Returns:
        The package's folder.

    Raises:
        SystemExit: The paper is a preprint, or the site has no PDF of it.
    """
    folder = _published(slug, papers)
    pdf = dist / "research" / slug / "paper.pdf"
    if not pdf.is_file():
        raise SystemExit(f"no {pdf}: run make build, which prints each paper's PDF")
    package = out / slug
    package.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(pdf, package / "paper.pdf")
    (package / "submission.md").write_text(submission(folder), encoding="utf-8")
    return package


def record(slug: str, url: str, papers: Path = PAPERS) -> None:
    """Record a published paper's alphaXiv URL in its ``CITATION.cff``.

    It adds a ``url`` identifier, or replaces the one there. The hash identifier stays.

    Args:
        slug: The paper's folder name.
        url: The paper's page on alphaXiv.
        papers: The folder that holds the papers.

    Raises:
        SystemExit: The paper is a preprint, or the URL is not an alphaXiv paper page.
    """
    folder = _published(slug, papers)
    if not ALPHAXIV_URL.fullmatch(url):
        raise SystemExit(f"{url!r} is not https://www.alphaxiv.org/abs/<id>")
    path = folder / "CITATION.cff"
    cff = yaml.safe_load(path.read_text(encoding="utf-8"))
    kept = [i for i in cff.get("identifiers", []) if i.get("description") != ALPHAXIV]
    cff["identifiers"] = [*kept, {"type": "url", "value": url, "description": ALPHAXIV}]
    write_citation(folder, cff)


def muse_issue(slug: str, papers: Path = PAPERS, run=None) -> str:
    """Open the issue that asks Muse to post a published paper to alphaXiv.

    Its label ``muse`` tells Muse to act on it, and ``scripts/next_issue.py`` never takes
    it. Its body holds the steps and each field of the form. It isn't opened twice: an open
    issue with the same title stands.

    Args:
        slug: The paper's folder name.
        papers: The folder that holds the papers.
        run: Runs a ``gh`` command and returns its standard output. The default calls
            ``gh`` itself.

    Returns:
        The issue's URL, or the line that says it is open already.
    """
    import json
    import subprocess

    def gh(*args: str, stdin: str | None = None) -> str:
        """Run ``gh`` with ``args``, and return its output.

        Args:
            *args: The arguments after ``gh``.
            stdin: Text to send to the command.

        Returns:
            The standard output.
        """
        done = subprocess.run(["gh", *args], input=stdin, capture_output=True, text=True,
                              check=True)  # fmt: skip
        return done.stdout

    run = run or gh
    folder = _published(slug, papers)
    text = (folder / "README.md").read_text(encoding="utf-8")
    issue_title = f"Post {slug} v{version(text)} to the alphaXiv AI Track"
    listed = run("issue", "list", "--repo", REPO, "--state", "open", "--label", MUSE_LABELS[0],
                 "--search", f"{issue_title} in:title", "--json", "title")  # fmt: skip
    if any(i["title"] == issue_title for i in json.loads(listed or "[]")):
        return f"open already: {issue_title}"
    steps = (
        "For Muse (`docs/muse.md`). Post this published paper to the alphaXiv AI Track "
        "(#5259).\n\n"
        "1. Build the package: `make build`, then "
        f"`uv run python scripts/papers.py submit {slug}`. "
        f"It writes `build/alphaxiv/{slug}/paper.pdf` and `submission.md`.\n"
        f"2. Upload `paper.pdf` with the fields below at {AI_TRACK}, from the project account.\n"
        f"3. Record the URL in a PR whose body says `Closes` and this issue's number: "
        f"`uv run python scripts/papers.py alphaxiv {slug} <url>`.\n\n"
    )
    labels = [arg for label in MUSE_LABELS for arg in ("--label", label)]
    return run("issue", "create", "--repo", REPO, "--title", issue_title, *labels, "--body-file",
               "-", stdin=steps + submission(folder)).strip()  # fmt: skip


def _parser() -> argparse.ArgumentParser:
    """The command line: one subcommand for each action.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check_cmd = sub.add_parser("check", help="Fail on a paper with no status, or a changed one.")
    check_cmd.add_argument(
        "--closing",
        default=None,
        help="Issues a PR closes, e.g. 4250,5394: fail if a line names one. "
        "Default: the issues that the branch closes, read from git (#6469).",
    )
    check_cmd.add_argument("--online", action="store_true",
                           help="Ask GitHub, and fail if a line names a closed issue.")  # fmt: skip
    sub.add_parser("numbers", help="Report missing abstract numbers and keyed value conflicts.")
    one = sub.add_parser("new", help="Give a paper its preprint status and citation file.")
    one.add_argument("slug")
    one.add_argument("--work", required=True, help='The issues still open, e.g. "#12 (x)".')
    sub.add_parser("publish", help="Publish a paper with no work left.").add_argument("slug")
    submit_cmd = sub.add_parser("submit", help="Write a published paper's alphaXiv package.")
    submit_cmd.add_argument("slug")
    submit_cmd.add_argument(
        "--issue", action="store_true", help="Open the issue that asks Muse to post it."
    )
    posted = sub.add_parser("muse-posted", help="Open the Muse issue of each paper posted to X.")
    posted.add_argument("posted", type=Path, help="The x-posted.json of a deploy.")
    url_cmd = sub.add_parser("alphaxiv", help="Record a published paper's alphaXiv URL.")
    url_cmd.add_argument("slug")
    url_cmd.add_argument("url")
    return parser


def main() -> int:
    """Run the command. Return the exit code."""
    parser = _parser()
    args = parser.parse_args()
    if args.command == "new":
        new(args.slug, args.work)
    elif args.command == "numbers":
        print("\n".join(number_findings()) or "No number findings in preprints.")
    elif args.command == "publish":
        publish(args.slug)
    elif args.command == "submit":
        if args.issue:  # Muse builds the package itself, so the issue needs no PDF here
            print(muse_issue(args.slug))
        else:
            print(f"Wrote {submit(args.slug)}: upload it from the project account.")
    elif args.command == "muse-posted":
        print("\n".join(muse_posted(args.posted, muse_issue)) or "No paper was posted.")
    elif args.command == "alphaxiv":
        record(args.slug, args.url)
    else:  # check: offline in lint, with --closing in CI, with --online nightly (#5395)
        found = check()
        if args.closing is None:  # make lint: no pull request, so read the branch (#6469)
            closing = paper_closing.branch_closing()
        else:
            closing = {int(n.strip().lstrip("#")) for n in args.closing.split(",") if n.strip()}
        if args.online:
            closing |= closed({n for left in work_left().values() for n in left})
        found += named(closing)
        print("\n".join(found) or "Every paper has its status and citation file.")
        return 1 if found else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
