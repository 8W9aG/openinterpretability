"""Model providers that can drive an experiment loop (issue #3245, docs/providers.md).

A provider profile, in ``openinterpretability/data/providers.toml``, says how to point Claude Code
(and LiteLLM) at a model provider. It gives the base URL, the model names, extra
environment, and where the API key lives. It never holds the key. :func:`key` reads it
from an environment variable or the macOS keychain. :func:`claude_env` puts it only in
the environment of the command that needs it.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import time
import tomllib
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path


@dataclass(frozen=True)
class Provider:
    """One profile from ``providers.toml``."""

    name: str
    model: str
    key_env: str
    base_url: str = ""
    small_model: str = ""
    key_keychain: str = ""
    key_required: bool = True
    litellm_model: str = ""
    proxy_config: str = ""
    proxy_port: int = 0
    reported_model: str = ""
    api: str = "anthropic"
    max_tokens: int = 0
    reasoning_effort: str = ""
    check_effort: str = ""  # ``output_config.effort`` for the reviewer's token check (#12843)
    env: dict[str, str] = field(default_factory=dict)

    @property
    def driver(self) -> str:
        """The model to record as the one that drove a session.

        Returns:
            ``reported_model``, or ``model`` when there is none.

        Examples:
            >>> Provider(name="p", model="m", key_env="K").driver
            'm'
            >>> Provider(name="p", model="m", key_env="K", reported_model="real").driver
            'real'
        """
        return self.reported_model or self.model

    @property
    def anthropic(self) -> bool:
        """True when Claude Code talks to Anthropic itself, so its own prices hold.

        Returns:
            Whether the profile has no base URL.

        Examples:
            >>> Provider(name="p", model="m", key_env="K").anthropic
            True
            >>> Provider(name="p", model="m", key_env="K", base_url="https://x").anthropic
            False
        """
        return not self.base_url


def profiles() -> dict[str, Provider]:
    """Every profile, by name.

    Returns:
        Each :class:`Provider`, keyed by its name.

    Examples:
        >>> profiles()["deepseek"].key_env
        'DEEPSEEK_API_KEY'
    """
    text = files("openinterpretability.data").joinpath("providers.toml").read_text(encoding="utf-8")
    return {name: Provider(name=name, **fields) for name, fields in tomllib.loads(text).items()}


def load(name: str) -> Provider:
    """The profile called ``name``; a ValueError names the known ones.

    Args:
        name: Provider profile name defined in ``providers.toml``.

    Returns:
        The profile.

    Raises:
        ValueError: No profile has this name.

    Examples:
        >>> load("anthropic").anthropic
        True
    """
    known = profiles()
    if name not in known:
        raise ValueError(f"unknown provider {name!r}; known: {', '.join(sorted(known))}")
    return known[name]


def main_checkout(cwd: Path | None = None) -> Path | None:
    """The repository's main checkout, also from a linked worktree; None outside git.

    Args:
        cwd: The folder to ask from; the current folder by default.

    Returns:
        The folder that holds the shared ``.git`` directory.

    >>> main_checkout(Path("/")) is None
    True
    """
    done = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        capture_output=True, text=True, check=False, cwd=cwd,
    )  # fmt: skip
    return Path(done.stdout.strip()).parent if done.returncode == 0 else None


def dotenv_paths() -> list[Path]:
    """Where to look for ``.env``: this folder, then the main checkout (#8421).

    A loop works in its own worktree (``../<repo>-loop``), and a git-ignored ``.env`` is
    not in a worktree. So a key in the main checkout's ``.env`` is found from there too.

    Returns:
        The paths in order, each once.

    Examples:
        >>> dotenv_paths()[0]
        PosixPath('.env')
    """
    paths = [Path(".env")]
    main = main_checkout()
    if main is not None and (main / ".env").resolve() != paths[0].resolve():
        paths.append(main / ".env")
    return paths


def _read_dotenv(name: str, path: Path) -> str | None:
    """``name``'s stripped non-empty value in the ``.env`` file at ``path``, or None.

    Args:
        name: The variable.
        path: The file.

    Returns:
        The value without quotes.
    """
    if not path.is_file():
        return None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, val = line.split("=", 1)
        if k.strip() == name and (found := val.strip().strip("\"'")):
            return found
    return None


def dotenv_value(name: str, dotenv: Path | None = None) -> str | None:
    """Read ``name`` from a git-ignored ``.env`` file, or return ``None`` when absent.

    Args:
        name: Environment variable name to look up.
        dotenv: Path to the ``.env`` file; by default each of :func:`dotenv_paths`.

    Returns:
        The stripped non-empty value, or ``None``.

    >>> dotenv_value("MISSING_KEY", Path("/nonexistent/.env")) is None
    True
    """
    for path in [dotenv] if dotenv is not None else dotenv_paths():
        if found := _read_dotenv(name, path):
            return found
    return None


def dotenv_key_for_model(model: str, dotenv: Path | None = None) -> str | None:
    """Return a provider's ``.env`` key for LiteLLM ``model`` when its env var is unset.

    Args:
        model: LiteLLM model string such as ``"deepseek/deepseek-flash"``.
        dotenv: Fallback ``.env`` path; defaults to ``Path('.env')``.

    Returns:
        The ``.env`` API key when the model's provider has a profile and its environment
        variable is unset, otherwise ``None``.

    >>> dotenv_key_for_model("unknown/model", Path("/nonexistent/.env")) is None
    True
    """
    prefix = model.split("/", 1)[0]
    provider = profiles().get(prefix)
    if provider is None or os.environ.get(provider.key_env, "").strip():
        return None
    return dotenv_value(provider.key_env, dotenv)


def key(provider: Provider, dotenv: Path | None = None) -> str | None:
    """The provider's API key; None when missing.

    The order is fixed (#8421): the environment variable ``key_env``, then ``.env``
    (:func:`dotenv_paths`), then the macOS keychain.

    Args:
        provider: The provider.
        dotenv: One ``.env`` path to read in place of :func:`dotenv_paths`.

    Returns:
        The key.

    Examples:
        >>> provider = Provider(name="p", model="m", key_env="P_KEY")
        >>> getfixture("monkeypatch").setenv("P_KEY", "sk-1")
        >>> key(provider)
        'sk-1'
    """
    if value := os.environ.get(provider.key_env, "").strip():
        return value
    if value := dotenv_value(provider.key_env, dotenv):
        return value
    from openinterpretability.core.legacy_names import keychain_services

    if not (provider.key_keychain and shutil.which("security")):
        return None
    for service in keychain_services(provider.key_keychain):  # the old name too (#4089)
        done = subprocess.run(
            ["security", "find-generic-password", "-s", service, "-w"],
            capture_output=True, text=True, check=False,
        )  # fmt: skip
        if done.returncode == 0 and done.stdout.strip():
            return done.stdout.strip()
    return None


def claude_env(provider: Provider, base: dict[str, str] | None = None) -> dict[str, str]:
    """The environment for Claude Code to drive with ``provider``.

    A ValueError says where to put the key when a provider needs one and has none.

    Args:
        provider: Provider profile supplying endpoint, model names, and credentials.
        base: Optional starting environment mapping. Defaults to ``os.environ``.

    Returns:
        The environment, as a new mapping.

    Raises:
        ValueError: The provider has no Anthropic API, or needs a key and has none.

    Examples:
        >>> provider = Provider(name="p", model="m", key_env="P_KEY")
        >>> getfixture("monkeypatch").setenv("P_KEY", "sk-1")
        >>> env = claude_env(provider, base={})
        >>> env["ANTHROPIC_MODEL"], env["ANTHROPIC_API_KEY"]
        ('m', 'sk-1')
    """
    if provider.api != "anthropic":
        raise ValueError(f"{provider.name} answers plain API calls only, not Claude Code")
    env = dict(os.environ if base is None else base)
    secret = key(provider)
    if secret is None and provider.key_required:
        where = f"${provider.key_env}"
        if provider.key_keychain:
            where += f" or the keychain entry {provider.key_keychain!r}"
        raise ValueError(f"no API key for {provider.name}: set {where}")
    small = provider.small_model or provider.model
    # Set the model names for each profile, also for a profile with no endpoint. Without
    # them, a subagent uses the model in its frontmatter, for example `sonnet`, and the
    # record names a model that did not answer (#13183).
    env["ANTHROPIC_MODEL"] = provider.model
    env["ANTHROPIC_DEFAULT_OPUS_MODEL"] = provider.model
    env["ANTHROPIC_DEFAULT_SONNET_MODEL"] = provider.model
    env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] = small
    env["CLAUDE_CODE_SUBAGENT_MODEL"] = small
    if provider.base_url:
        env["ANTHROPIC_BASE_URL"] = provider.base_url
        # A LiteLLM proxy with no master key accepts any token. The proxy itself reads
        # the provider's key from key_env.
        env["ANTHROPIC_AUTH_TOKEN"] = "sk-local-proxy" if provider.proxy_config else secret
        if provider.proxy_config and secret:
            env[provider.key_env] = secret
    elif secret:
        env["ANTHROPIC_API_KEY"] = secret
    env.update(provider.env)
    env["OPENINTERPRETABILITY_DRIVER_PROVIDER"] = provider.name
    env["OPENINTERPRETABILITY_DRIVER_MODEL"] = provider.driver
    return env


def litellm_env(provider: Provider, base: dict[str, str] | None = None) -> dict[str, str]:
    """The environment for LiteLLM calls to ``provider``: its key under ``key_env``.

    Args:
        provider: Provider profile whose API key environment variable is populated.
        base: Optional starting environment mapping. Defaults to ``os.environ``.

    Returns:
        The environment, as a new mapping.

    Examples:
        >>> provider = Provider(name="p", model="m", key_env="P_KEY")
        >>> getfixture("monkeypatch").setenv("P_KEY", "sk-1")
        >>> litellm_env(provider, base={})
        {'P_KEY': 'sk-1'}
    """
    env = dict(os.environ if base is None else base)
    if (secret := key(provider)) is not None:
        env[provider.key_env] = secret
    return env


def _listening(port: int) -> bool:
    """True when something accepts connections on 127.0.0.1:``port``.

    Args:
        port: Local TCP port number to probe on loopback.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def start_proxy(provider: Provider, env: dict[str, str], log: Path, wait_s: float = 8.0) -> None:
    """Start the provider's LiteLLM proxy unless it already listens. Raise if it doesn't start.

    Args:
        provider: Provider profile naming the proxy config file and port.
        env: Environment mapping passed to the spawned ``litellm`` process.
        log: File path where proxy standard output and standard error append.
        wait_s: Maximum seconds to wait for the proxy port to start listening.

    Raises:
        ValueError: The config or ``litellm`` is missing, or the proxy did not start.

    Examples:
        A provider with no proxy config needs no proxy:

        >>> provider = Provider(name="p", model="m", key_env="P_KEY")
        >>> start_proxy(provider, {}, Path("proxy.log"))
    """
    if not provider.proxy_config or _listening(provider.proxy_port):
        return
    config = Path(provider.proxy_config).expanduser()
    if not config.is_file():
        raise ValueError(f"{provider.name} needs a LiteLLM proxy config at {config}")
    if not shutil.which("litellm"):
        raise ValueError(f"{provider.name} needs the LiteLLM proxy: pip install 'litellm[proxy]'")
    with log.open("ab") as out:
        subprocess.Popen(
            ["litellm", "--config", str(config), "--host", "127.0.0.1",
             "--port", str(provider.proxy_port)],
            env=env, stdout=out, stderr=out, start_new_session=True,
        )  # fmt: skip
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        if _listening(provider.proxy_port):
            return
        time.sleep(0.5)
    raise ValueError(f"the {provider.name} proxy did not start; see {log}")


def annotate(session: Path, provider: Provider) -> None:
    """Record the real driver in a ``claude --output-format json`` session file.

    Claude Code prices every model as an Anthropic one, so for any other provider the
    session's dollar cost is wrong. It is kept as ``claude_code_cost_usd`` and the cost
    becomes unpriced (None), which ``open-interpretability costs`` reports as such.

    Args:
        session: Path to the JSON session file written by Claude Code.
        provider: Provider profile that drove the session.

    Examples:
        >>> provider = Provider(name="p", model="m", key_env="K", base_url="https://x")
        >>> session = getfixture("tmp_path") / "session.json"
        >>> _ = session.write_text('{"total_cost_usd": 2.5}')
        >>> annotate(session, provider)
        >>> found = json.loads(session.read_text())
        >>> found["driver"], found["total_cost_usd"], found["claude_code_cost_usd"]
        ({'provider': 'p', 'model': 'm'}, None, 2.5)
    """
    try:
        data = json.loads(session.read_bytes())
    except (OSError, ValueError):
        return
    if not isinstance(data, dict):
        return
    data["driver"] = {"provider": provider.name, "model": provider.driver}
    if not provider.anthropic and data.get("total_cost_usd") is not None:
        data["claude_code_cost_usd"] = data["total_cost_usd"]
        data["total_cost_usd"] = None
    session.write_bytes(json.dumps(data).encode())
