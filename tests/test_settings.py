import pytest

from predictor import settings
from predictor.errors import ConfigError, SettingMissing


def test_every_key_is_unset_by_default():
    assert settings.DEFAULTS == {}


def test_validate_min_sample_size():
    assert settings.validate_setting("min_sample_size", " 40 ") == "40"
    for bad in ("0", "-3", "1.5", "many", "", "1" * 10):
        with pytest.raises(ConfigError):
            settings.validate_setting("min_sample_size", bad)


def test_urls_are_loopback_http_only():
    assert settings.validate_setting("hub.url", "http://127.0.0.1:8707/") == "http://127.0.0.1:8707"
    for bad in ("https://127.0.0.1:8707", "http://example.com", "http://127.0.0.1:8707/v1", "ftp://127.0.0.1"):
        with pytest.raises(ConfigError):
            settings.validate_setting("screener.url", bad)


def test_token_files_are_absolute_paths():
    assert settings.validate_setting("hub.token_file", "/x/y.tok") == "/x/y.tok"
    with pytest.raises(ConfigError):
        settings.validate_setting("hub.token_file", "rel.tok")


def test_dates_and_months():
    assert settings.validate_setting("holdout.start", "2026-06-01") == "2026-06-01"
    with pytest.raises(ConfigError):
        settings.validate_setting("holdout.end", "2026-13-01")
    assert settings.validate_setting("evaluation.train_months", "6") == "6"
    with pytest.raises(ConfigError):
        settings.validate_setting("evaluation.test_months", "0")


def test_unknown_key():
    with pytest.raises(ConfigError, match="unknown key"):
        settings.validate_setting("min_sample", "3")


def test_require_names_the_first_missing_in_a_fixed_order():
    with pytest.raises(SettingMissing) as e:
        settings.require({"min_sample_size": "5"}, settings.REQUIRED_FOR_TRAIN)
    assert e.value.key == settings.REQUIRED_FOR_TRAIN[1] and e.value.key in str(e.value)
    assert settings.require({k: "x" for k in settings.REQUIRED_FOR_TRAIN}, settings.REQUIRED_FOR_TRAIN)


def test_min_sample_is_checked_first_and_alone_for_serving():
    with pytest.raises(SettingMissing) as e:
        settings.require({}, settings.REQUIRED_FOR_SERVE)
    assert e.value.key == "min_sample_size"
    assert settings.REQUIRED_FOR_SERVE == ("min_sample_size",)
