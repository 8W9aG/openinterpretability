"""The JSON Schema of an experiment record, as its file is stored (#3291)."""

import json
from pathlib import Path

import jsonschema
import pytest

from openinterpretability import record_schema
from openinterpretability.builder.compiler import OWNED_PATHS, compile_site
from openinterpretability.core.schemas import PROTOCOL_VERSION

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "wiki" / "experiments"
# The mutation run's copy of the repo has no archive (pyproject.toml, [tool.mutmut]).
needs_archive = pytest.mark.skipif(not ARCHIVE.is_dir(), reason="no record archive here")


def test_the_current_protocols_schema_is_committed_and_up_to_date(monkeypatch):
    monkeypatch.chdir(ROOT)
    assert record_schema.current() == Path("schema") / f"audit-record-{PROTOCOL_VERSION}.json"
    assert record_schema.main(["--check"]) == 0


@needs_archive
def test_record_files_slim_and_whole_validate_against_it():
    validator = jsonschema.Draft202012Validator(record_schema.schema())
    files = sorted((ARCHIVE).rglob("*.json"))
    files = files[:: max(1, len(files) // 80)]  # spread over the archive: old and new records
    raw = [json.loads(f.read_text()) for f in files]
    assert raw and not [e.message for r in raw for e in validator.iter_errors(r)][:3]
    slim = [r for r in raw if "evidence_sha256" in json.dumps(r["submission"].get("top_examples"))]
    assert slim and len(slim) < len(raw)  # both forms are among them


@needs_archive
def test_a_reference_is_allowed_only_where_the_store_puts_one():
    validator = jsonschema.Draft202012Validator(record_schema.schema())
    record = json.loads(next((ARCHIVE).rglob("*.json")).read_text())
    record["submission"]["top_examples"] = {"evidence_sha256": "a" * 64}
    record["verdict"]["explanation_scores"] = {"evidence_sha256": "b" * 64}
    assert not list(validator.iter_errors(record))
    record["submission"]["top_examples"] = {"evidence_sha256": "not a hash"}
    assert list(validator.iter_errors(record))
    record["submission"]["top_examples"] = []
    record["submission"]["claim"] = {"evidence_sha256": "a" * 64}  # not a stored field
    assert list(validator.iter_errors(record))


def test_the_file_is_written_checked_and_copied_to_the_site(tmp_path, capsys):
    folder = tmp_path / "new" / "schema"  # a folder and its parent that don't exist yet
    assert record_schema.main(["--folder", str(folder)]) == 0
    assert record_schema.main(["--folder", str(folder)]) == 0  # again, into the same folder
    path = folder / record_schema.file_name(PROTOCOL_VERSION)
    assert path.read_text() == record_schema.text() and record_schema.text().endswith("}\n")
    assert record_schema.main(["--check", "--folder", str(folder)]) == 0
    path.write_text("{}\n")
    assert record_schema.main(["--check", "--folder", str(folder)]) == 1
    assert capsys.readouterr().out == (f"{path}: missing or stale; run python -m "
                                       "openinterpretability.record_schema\n")  # fmt: skip
    (folder / "audit-record-0.1.json").write_text("{}\n")  # an older protocol's file stays
    copied = record_schema.copy_schemas(tmp_path / "site", folder)  # written as it is
    assert [p.name for p in copied] == ["audit-record-0.1.json", path.name]
    assert (tmp_path / "site" / "schema" / path.name).read_text() == "{}\n"


def test_the_build_serves_the_schemas_and_record_pages_link_them(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    compile_site([], tmp_path)
    assert (tmp_path / record_schema.current()).read_text() == record_schema.text()
    assert "schema" in OWNED_PATHS
    template = ROOT / "openinterpretability" / "builder" / "templates" / "units" / "experiment.html"
    assert 'href="{{ root }}{{ record_schema }}">its schema</a>' in template.read_text()
