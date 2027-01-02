"""One loop's stop marker, which `scripts/experiment-loop.sh --stop` touches (#13536)."""

import subprocess

from openinterpretability.loops.experiment_loop_helpers import (
    STOP_MARKER,
    loop_stop_marker,
    stop_asked,
)


def test_a_worktree_has_its_marker_in_its_git_folder(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    assert loop_stop_marker(tmp_path) == (tmp_path / ".git" / STOP_MARKER).resolve()


def test_a_folder_outside_git_has_no_marker(tmp_path):
    assert loop_stop_marker(tmp_path) is None


def test_the_marker_stops_the_loop_once_and_goes(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OPENINTERPRETABILITY_STOP_FILE", str(tmp_path / "stop"))
    marker = tmp_path / STOP_MARKER
    assert stop_asked(None) is False and stop_asked(marker) is False
    marker.touch()
    assert stop_asked(marker) is True and not marker.exists()
    assert capsys.readouterr().out == "Stopping: asked to stop (--stop).\n"
    assert stop_asked(marker) is False


def test_the_stop_file_stops_every_loop_and_stays(tmp_path, monkeypatch, capsys):
    stop = tmp_path / "stop"
    stop.touch()
    monkeypatch.setenv("OPENINTERPRETABILITY_STOP_FILE", str(stop))
    marker = tmp_path / STOP_MARKER
    marker.touch()
    assert stop_asked(marker) is True and stop.exists() and marker.exists()
    assert capsys.readouterr().out == f"Stopping: {stop} exists.\n"
