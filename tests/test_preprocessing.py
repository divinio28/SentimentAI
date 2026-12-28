import pytest

from src.errors import EmptyTextError, InvalidTextError, TextTooLongError
from src.preprocessing import preprocess_text, validate_text


@pytest.mark.parametrize("value", [None, 42, 3.5, ["texte"], {"text": "a"}, b"octets"])
def test_non_string_is_rejected(value):
    with pytest.raises(InvalidTextError):
        validate_text(value, 100)


@pytest.mark.parametrize("value", ["", "   ", "\n\t ", "\u200b\u200b", "\x00\x07"])
def test_text_without_visible_content_is_rejected(value):
    with pytest.raises(EmptyTextError):
        validate_text(value, 100)


def test_length_limit_is_inclusive():
    assert validate_text("a" * 10, 10) == "a" * 10
    with pytest.raises(TextTooLongError) as caught:
        validate_text("a" * 11, 10)
    assert caught.value.params == {"actual": 11, "limit": 10}


@pytest.mark.parametrize(
    "text",
    [
        "J'adore ça, c'est très réussi !!!",
        "Génial 😍🔥",
        "Famille 👨‍👩‍👧 et cœur ❤️",
        "MAJUSCULES et ponctuation ?!...",
        "😊",
    ],
)
def test_accents_emojis_case_and_punctuation_are_kept(text):
    assert preprocess_text(text) == text


def test_mentions_and_links_are_masked():
    text = "@marie regarde https://exemple.fr/page @ midi"
    assert preprocess_text(text) == "@user regarde http @ midi"


def test_decomposed_accents_are_composed():
    assert preprocess_text("e\u0301te\u0301") == "été"


def test_whitespace_and_control_characters_are_cleaned():
    assert preprocess_text("  un\n\ndeux\t trois\x00quatre ") == "un deux trois quatre"
