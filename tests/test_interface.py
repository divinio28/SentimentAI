import string

import pytest

from src import errors
from src.interface import batch_rows, render_about, render_header, render_outcome
from src.language import EXAMPLES, TRANSLATIONS, translate_error
from tests.conftest import MODEL_DETAILS

ERROR_CLASSES = [errors.SentimentAIError, *errors.SentimentAIError.__subclasses__()]


def _placeholders(text):
    return {name for _, name, _, _ in string.Formatter().parse(text) if name}


def test_both_languages_define_the_same_keys_and_placeholders():
    french, english = TRANSLATIONS["fr"], TRANSLATIONS["en"]
    assert french.keys() == english.keys()
    for key in french:
        assert _placeholders(french[key]) == _placeholders(english[key]), key


@pytest.mark.parametrize("lang", ["fr", "en"])
@pytest.mark.parametrize("error_class", ERROR_CLASSES)
def test_every_error_has_a_translation(lang, error_class):
    params = dict.fromkeys(_placeholders(error_class.template), 7)
    message = translate_error(lang, error_class(**params).to_dict())
    assert message and "{" not in message


def test_prediction_is_rendered_in_the_selected_language(api):
    outcome = {"result": api.predict("good app")}
    assert "<strong>Positif</strong>" in render_outcome(outcome, "fr")
    assert "80,0 %" in render_outcome(outcome, "fr")
    assert "<strong>Positive</strong>" in render_outcome(outcome, "en")
    assert "80.0%" in render_outcome(outcome, "en")


def test_user_text_is_escaped(api):
    html = render_outcome({"result": api.predict("good <script>alert(1)</script>")}, "fr")
    assert "<script>" not in html
    assert "&lt;script&gt;" in html


def test_batch_rows_translate_labels_and_errors(api):
    rows = batch_rows(api.predict_batch(["bad", ""])["results"], "fr")
    assert rows[0] == ["bad", "Négatif", "70,0 %"]
    assert "vide" in rows[1][1]


@pytest.mark.parametrize("lang", ["fr", "en"])
def test_static_content(lang):
    assert "data:image/png;base64," in render_header(lang)
    assert "fake/model" in render_about({"available": True, **MODEL_DETAILS}, lang)
    assert "fake/model" in render_about({"available": False, "model_id": "fake/model"}, lang)


def test_examples_cover_every_class_twice():
    tones = [tone for _, tone in EXAMPLES]
    assert {tone: tones.count(tone) for tone in tones} == {
        "positive": 2,
        "neutral": 2,
        "negative": 2,
    }
