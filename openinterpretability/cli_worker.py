"""``open-interpretability worker``: keep models loaded for the commands of a session (#8210)."""

from __future__ import annotations

from pathlib import Path

import click

from openinterpretability.cli import cli
from openinterpretability.model_worker import IDLE_MINUTES, WORKER_ENV


@cli.command(name="worker")
@click.option(
    "--socket", "socket_path", type=click.Path(dir_okay=False, path_type=Path),
    help=f"The Unix socket to listen on. Export {WORKER_ENV} with the same path. Default: "
    "openinterpretability-worker.sock in $XDG_RUNTIME_DIR, else the system's temp folder.",
)  # fmt: skip
@click.option("--idle-minutes", default=IDLE_MINUTES, show_default=True,
              type=click.FloatRange(min=0, min_open=True),
              help="Stop after this long without a request.")  # fmt: skip
def worker_command(socket_path: Path | None, idle_minutes: float) -> None:
    """Run a worker that keeps models loaded, so that each model step loads its model once.

    You don't have to start it: when the variable names a socket with no worker, the first
    model step starts one there, which stops after 15 idle minutes. Each `audit`, `verify`,
    `review`, `score`, `measure` or `activations` runs in the worker, which keeps the models
    it loaded. Other commands, and every command when the variable isn't set, run in their
    own process as before.
    \f

    Args:
        socket_path: The socket, or None for :func:`~.model_worker.default_socket`.
        idle_minutes: How long the worker waits for a request before it stops.

    Raises:
        click.BadParameter: The socket's path is too long.
    """
    from openinterpretability.model_worker import default_socket, serve, socket_problem

    socket_path = socket_path or default_socket()
    if problem := socket_problem(socket_path):
        raise click.BadParameter(problem, param_hint="--socket")
    serve(socket_path, idle_minutes)
