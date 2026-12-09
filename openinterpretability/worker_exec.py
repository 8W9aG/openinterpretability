"""Run one forwarded CLI command inside :mod:`openinterpretability.model_worker`."""

from __future__ import annotations

import contextlib
import json
import os
import traceback

WORKER_ENV = "OPENINTERPRETABILITY_WORKER"
"""The variable that names the worker's socket. When it is unset, nothing is forwarded."""


class _Stream:
    """A text stream that sends each write to the client as one JSON line under ``key``.

    Args:
        conn: The client's connection.
        key: ``out`` or ``err``.
    """

    def __init__(self, conn, key: str) -> None:
        self.conn, self.key = conn, key

    def write(self, text: str | bytes) -> int:
        """Send ``text`` to the client.

        Args:
            text: What the command wrote. Bytes are decoded as UTF-8.

        Returns:
            The length written, as a stream returns it.
        """
        if isinstance(text, bytes):  # click.echo can write bytes
            # "UTF-8" names the same codec as "utf-8".
            text = text.decode("utf-8", errors="replace")  # pragma: no mutate, equivalent
        if text:
            line = json.dumps({self.key: text}) + "\n"
            self.conn.sendall(line.encode())
        return len(text)

    def flush(self) -> None:
        """No-op because :meth:`write` sends each write at once."""
        pass

    def isatty(self) -> bool:
        """Return False to suppress progress bars over the socket."""
        return False


@contextlib.contextmanager
def _as_client(cwd: str, env: dict[str, str]):
    """Run the block in the client's working directory and environment, then restore ours.

    Args:
        cwd: The client's working directory.
        env: The client's environment.

    Yields:
        Nothing: the block runs as the client.
    """
    here, ours = os.getcwd(), dict(os.environ)
    os.chdir(cwd)
    os.environ.clear()
    os.environ.update(env)
    try:
        yield
    finally:
        os.chdir(here)
        os.environ.clear()
        os.environ.update(ours)


def run_request(request: dict, out, err) -> int:
    """Run one forwarded command in this process, as :func:`main` would, and return its code.

    Args:
        request: ``argv``, ``cwd`` and ``env``, as the client sent them.
        out: Where the command's stdout goes.
        err: Where its stderr goes.

    Returns:
        The exit code. This repo's and labinacan's errors print as ``error: ...`` and give
        1, as :func:`main` prints them. Any other exception prints its traceback and gives 1.
        A GPU failure isn't retried here, because the retry starts the process again.
    """
    import click
    from labinacan.errors import LabinacanError

    from openinterpretability.cli import cli
    from openinterpretability.core.exceptions import OpenInterpretabilityError

    with (
        _as_client(request["cwd"], request["env"]),
        contextlib.redirect_stdout(out),
        contextlib.redirect_stderr(err),
    ):
        try:
            cli.main(args=request["argv"], prog_name="open-interpretability", standalone_mode=False)
        except SystemExit as exc:  # a command's own exit, or SystemExit("message")
            if isinstance(exc.code, int) or exc.code is None:
                return exc.code or 0
            print(exc.code, file=err)
            return 1
        except click.exceptions.Exit as exc:
            return exc.exit_code
        except click.ClickException as exc:  # standalone_mode=False lets these through
            # Our stderr is the client's in this block, so file=None writes to err too.
            exc.show(file=err)  # pragma: no mutate, equivalent
            return exc.exit_code
        except click.Abort:
            print("Aborted!", file=err)
            return 1
        except (OpenInterpretabilityError, LabinacanError) as exc:
            print(f"error: {exc}", file=err)
            return 1
        except Exception:  # any failure of the command; the worker carries on
            traceback.print_exc(file=err)
            print("The worker doesn't retry a GPU failure: run the command without "
                  f"{WORKER_ENV} for that.", file=err)  # fmt: skip
            return 1
    return 0
