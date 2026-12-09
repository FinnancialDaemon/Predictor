"""Where the Predictor keeps its files, and on which port it listens.

    PREDICTOR_HOME (default ~/.predictor)            --home DIR overrides it
      FINNDAEMON_HOME (or the old FINDAEMON_HOME), when PREDICTOR_HOME is unset, is the shared base: the home is <base>/predictor
      secrets/                    pg.dsn and token files (mode 600), directory mode 700, outside any repo
      instances/<name>/           run/, logs/

An instance name separates data sets (`default`, `paper`, `live`). Ports: base 8700 (8800 for an instance named `live`)
+ 5 = 8708 / 8808; `--port` or PREDICTOR_PORT overrides.
"""
from __future__ import annotations

import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path

from .errors import ConfigError

DEFAULT_INSTANCE = "default"
NAME_RE = re.compile(r"^[a-z][a-z0-9_-]{0,19}\Z")
PORT_OFFSET = 8


def predictor_home() -> Path:
    """PREDICTOR_HOME, else $FINNDAEMON_HOME/predictor, else ~/.predictor (empty counts as unset); always absolute."""
    raw = os.environ.get("PREDICTOR_HOME")
    if raw:
        return Path(raw).expanduser().absolute()
    base = os.environ.get("FINNDAEMON_HOME") or os.environ.get("FINDAEMON_HOME")      # FINDAEMON_*: the pre-rename spelling (D43)
    if base:
        return (Path(base).expanduser() / "predictor").absolute()
    return (Path.home() / ".predictor").absolute()


def install_prefix(home: Path) -> Path:
    """The install prefix: the parent of $FINNDAEMON_HOME (or the old FINDAEMON_HOME), which the installer sets to `<prefix>/var`; else the Predictor home itself."""
    base = os.environ.get("FINNDAEMON_HOME") or os.environ.get("FINDAEMON_HOME")
    return Path(base).expanduser().absolute().parent if base else home


def proxy_installed(instance) -> bool:
    """True when the installer's marker `<prefix>/etc/proxy.installed` exists (only its presence is checked)."""
    return (install_prefix(instance.home) / "etc" / "proxy.installed").exists()


def secret_file_state(path: Path) -> str:
    """`ok` (regular file, mode exactly 600), `missing`, `bad_mode` or `not_file`. Never reads the content."""
    try:
        st = path.stat()
    except FileNotFoundError:
        return "missing"
    except OSError:
        return "not_file"
    if not stat.S_ISREG(st.st_mode):
        return "not_file"
    return "ok" if stat.S_IMODE(st.st_mode) == 0o600 else "bad_mode"


def require_secret_file(path: Path, what: str = "secret file") -> Path:
    """Return `path` when it is a mode-600 regular file, else raise ConfigError (the message holds no content)."""
    state = secret_file_state(path)
    if state == "missing":
        raise ConfigError(f"{what} is missing: {path}")
    if state == "bad_mode":
        raise ConfigError(f"{what} must be mode 600: chmod 600 {path}")
    if state == "not_file":
        raise ConfigError(f"{what} is not a regular file: {path}")
    return path


@dataclass(frozen=True)
class Instance:
    name: str
    home: Path
    port_override: int | None = None

    @property
    def root(self) -> Path: return self.home / "instances" / self.name
    @property
    def run_dir(self) -> Path: return self.root / "run"
    @property
    def logs_dir(self) -> Path: return self.root / "logs"
    @property
    def secrets_dir(self) -> Path: return self.home / "secrets"
    @property
    def pg_dsn_file(self) -> Path: return self.secrets_dir / "pg.dsn"
    @property
    def pidfile(self) -> Path: return self.run_dir / "predictor.pid"
    @property
    def logfile(self) -> Path: return self.logs_dir / "predictor.log"

    @property
    def port(self) -> int:
        if self.port_override is not None:
            return self.port_override
        env = os.environ.get("PREDICTOR_PORT", "").strip()
        if env:
            if not env.isdigit() or not 0 <= int(env) <= 65535:
                raise ConfigError("PREDICTOR_PORT must be a port number")
            return int(env)
        return (8800 if self.name == "live" else 8700) + PORT_OFFSET

    def secrets_dir_state(self) -> str:
        """`ok` (a directory, mode 700), `missing`, `bad_mode` or `not_dir`."""
        try:
            st = self.secrets_dir.stat()
        except FileNotFoundError:
            return "missing"
        if not stat.S_ISDIR(st.st_mode):
            return "not_dir"
        return "ok" if stat.S_IMODE(st.st_mode) == 0o700 else "bad_mode"


def get_instance(name: str | None = None, home: Path | str | None = None, port: int | None = None) -> Instance:
    name = name or os.environ.get("PREDICTOR_INSTANCE") or DEFAULT_INSTANCE
    if not NAME_RE.fullmatch(name):
        raise ConfigError("bad instance name: use a lowercase letter, then letters, digits, - or _ (max 20)")
    if port is not None and not 0 <= port <= 65535:
        raise ConfigError("the port must be 0..65535")
    return Instance(name, Path(home).expanduser().absolute() if home else predictor_home(), port)
