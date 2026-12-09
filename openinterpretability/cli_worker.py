"""``open-interpretability worker``: keep models loaded for the commands of a session (#8210)."""

from __future__ import annotations

from pathlib import Path

import click

from openinterpretability.cli import cli
from openinterpretability.model_worker import IDLE_MINUTES, SHARED_ENV, WORKER_ENV


@cli.command(name="worker")
@click.option(
    "--socket", "socket_path", type=click.Path(dir_okay=False, path_type=Path),
    help=f"The Unix socket to listen on. Export {WORKER_ENV} with the same path. Default: "
    "openinterpretability-worker.sock in $XDG_RUNTIME_DIR, else the system's temp folder.",
)  # fmt: skip
@click.option("--idle-minutes", default=IDLE_MINUTES, show_default=True,
              type=click.FloatRange(min=0, min_open=True),
              help="Stop after this long without a request.")  # fmt: skip
@click.option("--stop", "stop_worker", is_flag=True,
              help=f"Stop the running worker on --socket, else ${WORKER_ENV}, else the "
              "default socket, and exit. Run it after a session's last model step, so that "
              "the session doesn't wait for the worker (#9223).")  # fmt: skip
def worker_command(socket_path: Path | None, idle_minutes: float, stop_worker: bool) -> None:
    """Run a worker that keeps models loaded, so that each model step loads its model once.

    You don't have to start it. When the variable names a socket with no worker, the first
    model step starts one there. That worker stops after 15 idle minutes. Each `audit`,
    `verify`, `review`, `score`, `measure` or `activations` runs in the worker. Other
    commands, and any command without the variable, run in their own process as before. In
    a batch of sessions that share one worker, the batch runner owns the worker, so this
    command and --stop do nothing. If a worker already answers on the socket, this command
    uses it and starts no second one.
    \f

    Args:
        socket_path: The socket, or None for :func:`~.model_worker.default_socket`.
        idle_minutes: How long the worker waits for a request before it stops.
        stop_worker: Stop the running worker instead of starting one.

    Raises:
        click.BadParameter: The socket's path is too long.
    """
    import os

    from openinterpretability.model_worker import (
        default_socket,
        ping,
        serve,
        socket_problem,
        stop,
    )

    if os.environ.get(SHARED_ENV) == "1":  # a batch runner started the worker and stops it
        click.echo(f"worker: the batch's shared worker on ${WORKER_ENV} serves this session; "
                   "nothing to do")  # fmt: skip
        return
    if stop_worker:
        target = str(socket_path or os.environ.get(WORKER_ENV) or default_socket())
        if stop(target):
            click.echo(f"worker: stopped the worker on {target}")
        else:
            click.echo(f"worker: no worker on {target}; nothing to stop")
        return
    socket_path = socket_path or default_socket()
    if problem := socket_problem(socket_path):
        raise click.BadParameter(problem, param_hint="--socket")
    if ping(str(socket_path)):  # serve would remove a live worker's socket (#9224)
        click.echo(f"worker: a worker already answers on {socket_path}; using it")
        return
    serve(socket_path, idle_minutes)
