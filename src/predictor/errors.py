"""Errors. Messages never echo secrets or paths."""


class PredictorError(Exception):
    """Base class; `code` is a fixed vocabulary word."""
    code = "error"

    def __init__(self, reason: str = ""):
        super().__init__(reason)
        self.reason = reason


class ConfigError(PredictorError):
    code = "config"


class DatabaseError(PredictorError):
    """The database cannot be reached or refused us. The reason is a fixed word, never driver text (it can hold a DSN)."""
    code = "database_unavailable"


class JobBusy(PredictorError):
    code = "job_busy"


class SettingMissing(PredictorError):
    """An owner setting that has no default is unset. `key` names it; nothing was done."""
    code = "not_configured"

    def __init__(self, key: str, what: str = ""):
        super().__init__(f"{key} is not set by the owner (no default exists)" + (f"; {what}" if what else ""))
        self.key = key


class BelowMinimum(PredictorError):
    """Fewer closed, filled records than the owner's min_sample_size: nothing is trained, scored or served."""
    code = "below_minimum"

    def __init__(self, have: int, need: int):
        super().__init__(f"{have} usable closed record(s), min_sample_size is {need}")
        self.have, self.need = have, need


class RemoteError(PredictorError):
    """A read of Registrar-Hub or the Screener failed. `dependency` True: record nothing, exit 3."""
    code = "remote_unavailable"
    dependency = True


class RemoteAuthError(RemoteError):
    """401 or 403: the token is missing, expired or lacks the scope."""
    code = "remote_auth"


class RemoteMalformed(RemoteError):
    code = "remote_malformed"


class RemoteNotFound(RemoteError):
    code = "not_found"
    dependency = False


class RemoteNotConfigured(RemoteError):
    """The remote answered 503 not_configured (its own owner setting is unset). Not an outage."""
    code = "remote_not_configured"
    dependency = False


class RemoteConfigError(RemoteError):
    """Bad base URL or token file."""
    code = "invalid_remote_config"
    dependency = False


class AuthError(PredictorError):
    """A token was refused or a token command was invalid. `token_id` is set when the presented id named a real token."""
    code = "auth"

    def __init__(self, reason: str = "", token_id: str | None = None):
        super().__init__(reason)
        self.token_id = token_id


# Exit codes of every command and job (predictor.md section 2, as the Screener).
EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2
EXIT_UNAVAILABLE = 3   # database or a dependency down, or a job lock held
EXIT_NO_POLICY = 4     # an owner setting unset or the record below min_sample_size: nothing was done


class NoModel(PredictorError):
    """`score` found no trained model: run `predictor train` first."""
    code = "no_model"


class TrainError(PredictorError):
    code = "train_failed"
