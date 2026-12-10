import os
import stat

import pytest

from predictor import config
from predictor.errors import ConfigError


def test_home_resolution(monkeypatch, tmp_path):
    monkeypatch.delenv("PREDICTOR_HOME", raising=False)
    monkeypatch.delenv("FINDAEMON_HOME", raising=False)
    monkeypatch.delenv("FINNDAEMON_HOME", raising=False)
    assert config.predictor_home() == config.Path.home().absolute() / ".predictor"
    monkeypatch.setenv("FINDAEMON_HOME", str(tmp_path / "old"))
    assert config.predictor_home() == tmp_path / "old" / "predictor"
    monkeypatch.setenv("FINNDAEMON_HOME", str(tmp_path))
    assert config.predictor_home() == tmp_path / "predictor"
    monkeypatch.setenv("PREDICTOR_HOME", str(tmp_path / "x"))
    assert config.predictor_home() == tmp_path / "x"


def test_ports(monkeypatch, tmp_path):
    monkeypatch.delenv("PREDICTOR_PORT", raising=False)
    assert config.get_instance(None, tmp_path).port == 8708
    assert config.get_instance("live", tmp_path).port == 8808
    assert config.get_instance("live", tmp_path, port=1234).port == 1234
    monkeypatch.setenv("PREDICTOR_PORT", "9999")
    assert config.get_instance(None, tmp_path).port == 9999
    monkeypatch.setenv("PREDICTOR_PORT", "abc")
    with pytest.raises(ConfigError):
        config.get_instance(None, tmp_path).port


def test_bad_instance_name(tmp_path):
    with pytest.raises(ConfigError):
        config.get_instance("Bad Name", tmp_path)


def test_secret_file_modes(tmp_path):
    f = tmp_path / "t"
    assert config.secret_file_state(f) == "missing"
    f.write_text("x")
    os.chmod(f, 0o644)
    assert config.secret_file_state(f) == "bad_mode"
    with pytest.raises(ConfigError, match="mode 600"):
        config.require_secret_file(f)
    os.chmod(f, 0o600)
    assert config.secret_file_state(f) == "ok"
    assert config.require_secret_file(f) == f
    assert stat.S_IMODE(f.stat().st_mode) == 0o600
