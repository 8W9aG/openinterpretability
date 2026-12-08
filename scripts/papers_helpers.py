"""Citation, frozen-hash and alphaXiv submission helpers for ``scripts/papers.py``."""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # the paper_* modules beside it

from labinacan.config import config, site_url, use  # noqa: E402
from paper_abstract import abstract  # noqa: E402

use(Path(__file__).resolve().parents[1] / "pyproject.toml")  # this repository's values (#6629)

from labinacan.site.alphaxiv import ALPHAXIV  # noqa: E402
from labinacan.site.research import ADDENDA, _read_paper, paper_status  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GROUP = {"name": config().name}  # the group author of every paper, after its people
SITE = f"{site_url()}research/"
REPO = config().repo_url
LICENCE = "CC BY 4.0"  # the maintainer's choice on #5259 (decision 2)
SPDX_LICENCE = "CC-BY-4.0"  # the same licence as an SPDX ID, for CITATION.cff (#9006)
AI_TRACK = "https://www.alphaxiv.org/ai-track"
CATEGORIES = ("cs.LG", "cs.AI")
DATASET = re.compile(r"https://huggingface\.co/datasets/[\w.\-]+/[\w.\-]+")
DISCLOSURE = (
    "AI agents (Claude models in Claude Code) ran the experiments and wrote the text. The "
    "paper's text names which models proposed, reviewed, wrote and narrated the work."
)


def title(text: str) -> str:
    """The paper's level-1 heading.

    Args:
        text: Markdown text of the paper's README.

    Returns:
        The paper's title text without the leading ``# ``.
    """
    return next(line[2:].strip() for line in text.splitlines() if line.startswith("# "))


def frozen_hash(folder: Path) -> str:
    """SHA-256 of the text above the addenda and of each results file, in name order.

    Args:
        folder: Paper directory holding ``README.md`` and results files.

    Returns:
        Prefixed SHA-256 digest string ``sha256:...``.
    """
    digest = hashlib.sha256()
    text = (folder / "README.md").read_text(encoding="utf-8").split(ADDENDA)[0].rstrip()
    digest.update(text.encode())  # trailing blank lines don't count, so an addendum can start
    for path in sorted(folder.glob("results*.jsonl")):
        digest.update(path.name.encode() + b"\n" + path.read_bytes())
    return "sha256:" + digest.hexdigest()


def authors(root: Path = ROOT) -> list[dict]:
    """Every paper's authors: the people of the root ``CITATION.cff``, then the group.

    The maintainer decided on 2026-11-19 to be an author of every paper (#5260). The
    agents' part goes in each paper's text, not in this list.

    Args:
        root: The repository's root, which holds the root ``CITATION.cff``.

    Returns:
        Author metadata mappings in citation order.
    """
    people = yaml.safe_load((root / "CITATION.cff").read_text(encoding="utf-8"))["authors"]
    return [*people, GROUP]


def citation(folder: Path, date: str, version: str, digest: str | None = None) -> dict:
    """The paper's ``CITATION.cff``, as a mapping.

    Args:
        folder: Paper directory holding ``README.md``.
        date: Release date string for ``date-released``.
        version: Paper version string, such as ``preprint`` or ``1.0``.
        digest: Optional frozen SHA-256 identifier string for a published paper.

    Returns:
        Citation metadata dictionary ready for YAML serialization.
    """
    cff = {
        "cff-version": "1.2.0",
        "message": "If you use this paper, please cite it as below.",
        "type": "article",
        "title": title((folder / "README.md").read_text(encoding="utf-8")),
        "authors": authors(),
        "date-released": date,
        "version": version,
        "url": f"{SITE}{folder.name}/index.html",
        "repository-code": REPO,
        "license": SPDX_LICENCE,
    }
    if digest:
        cff["identifiers"] = [{"type": "other", "value": digest,
                               "description": "SHA-256 of the published text above its "
                               "addenda, and of its results files"}]  # fmt: skip
    return cff


def write_citation(folder: Path, cff: dict) -> None:
    """Write ``CITATION.cff`` in ``folder``.

    Args:
        folder: Paper directory that gets ``CITATION.cff``.
        cff: Citation metadata mapping to serialize as YAML.
    """
    text = yaml.safe_dump(cff, sort_keys=False, allow_unicode=True, width=1000)
    (folder / "CITATION.cff").write_text(text, encoding="utf-8")


def _published(slug: str, papers: Path) -> Path:
    """The folder of a published paper.

    Args:
        slug: The paper's folder name.
        papers: The folder that holds the papers.

    Returns:
        The paper's folder.

    Raises:
        SystemExit: The paper is a preprint, or has no status line.
    """
    folder = papers / slug
    status = paper_status((folder / "README.md").read_text(encoding="utf-8"))
    if status is None or status.preprint:
        raise SystemExit(f"{slug} is not published: only a published paper goes to alphaXiv")
    return folder


def version(text: str) -> int:
    r"""The alphaXiv version of a published paper: 1, and 1 more for each dated addendum.

    Args:
        text: The paper's README.

    Returns:
        The version number.

    Examples:
        >>> version("# T\n\nText.")
        1
        >>> version("# T\n\n## Addenda\n\n### 2026-12-01\n\nA fix.\n\n### 2027-01-02\n\nMore.")
        3
    """
    addenda = text.split(ADDENDA, 1)[1] if ADDENDA in text else ""
    return 1 + len(re.findall(r"^### \d{4}-\d{2}-\d{2}", addenda, re.M))


def submission(folder: Path) -> str:
    """The text of ``submission.md``: each field of alphaXiv's form for one paper.

    Args:
        folder: The paper's folder.

    Returns:
        The Markdown text.
    """
    text = (folder / "README.md").read_text(encoding="utf-8")
    paper = _read_paper(folder, REPO)
    names = [a.get("name") or f"{a['given-names']} {a['family-names']}" for a in authors()]
    doi = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))["doi"]
    files = sorted(p.name for p in folder.glob("results*.jsonl"))
    links = [f"{SITE}{folder.name}/index.html", f"{REPO}/tree/main/papers/{folder.name}",
             *(f"{REPO}/blob/main/papers/{folder.name}/{f}" for f in files),
             *sorted(set(DATASET.findall(text))), f"https://doi.org/{doi}"]  # fmt: skip
    lines = [
        f"# alphaXiv AI Track submission: {folder.name}",
        "",
        f"Upload `paper.pdf` with these fields from the project account, at {AI_TRACK}.",
        f"Then record the URL: `uv run python scripts/papers.py alphaxiv {folder.name} <url>`.",
        "",
        f"- **Title:** {paper.title}",
        f"- **Authors, in order:** {'; '.join(names)}",
        f"- **Licence:** {LICENCE}",
        f"- **Categories:** {', '.join(CATEGORIES)}",
        f"- **Track:** {ALPHAXIV}",
        f"- **Version:** {version(text)}",
        "- **File:** `paper.pdf`, beside this file",
        f"- **Disclosure:** {DISCLOSURE}",
        "",
        "## Abstract",
        "",
        abstract(text),
        "",
        "## Links",
        "",
        *(f"- {link}" for link in links),
        "",
    ]
    return "\n".join(lines)
