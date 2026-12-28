import pytest

from config import DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION, Settings


def test_defaults_pin_the_model_revision():
    settings = Settings.from_env({})
    assert settings.model_id == DEFAULT_MODEL_ID
    assert settings.model_revision == DEFAULT_MODEL_REVISION


def test_default_revision_is_not_applied_to_another_model():
    assert Settings.from_env({"SENTIMENT_MODEL_ID": "other/model"}).model_revision is None


def test_limits_can_be_overridden():
    assert Settings.from_env({"SENTIMENT_MAX_CHARACTERS": "300"}).max_characters == 300


@pytest.mark.parametrize("value", ["0", "-3", "abc"])
def test_invalid_limits_are_rejected(value):
    with pytest.raises(ValueError, match="SENTIMENT_MAX_BATCH_ITEMS"):
        Settings.from_env({"SENTIMENT_MAX_BATCH_ITEMS": value})
