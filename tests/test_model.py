import pytest
import sentencepiece
import torch

from src.errors import InferenceError, ModelUnavailableError
from src.model import SentimentModel


@pytest.fixture(scope="module")
def tiny_model(tiny_model_dir):
    return SentimentModel.load(str(tiny_model_dir))


def test_labels_come_from_the_model_configuration(tiny_model):
    assert tiny_model.labels == ("negative", "neutral", "positive")


def test_token_limit_accounts_for_roberta_position_offset(tiny_model):
    assert tiny_model.max_tokens == 512


@pytest.mark.parametrize(
    "text", ["J'adore cette application 😊", "Très  bien, l'université !", "I love it 漢"]
)
def test_token_ids_follow_the_xlm_roberta_layout(tiny_model, tiny_model_dir, text):
    """Un décalage d'identifiants donnerait des prédictions fausses sans aucune erreur.

    Dans XLM-RoBERTa, <s>=0, <pad>=1, </s>=2, <unk>=3 et chaque autre identifiant
    SentencePiece est décalé de 1.
    """
    reference = sentencepiece.SentencePieceProcessor(
        model_file=str(tiny_model_dir / "sentencepiece.bpe.model")
    )
    pieces = [3 if i == reference.unk_id() else i + 1 for i in reference.encode(text)]
    assert tiny_model.tokenizer(text)["input_ids"] == [0, *pieces, 2]


def test_probabilities_are_a_distribution(tiny_model):
    rows = tiny_model.predict_probabilities(["J'adore ça 😊", "Ce service est mauvais."])
    assert len(rows) == 2
    for row in rows:
        assert len(row) == 3
        assert all(0 <= value <= 1 for value in row)
        assert sum(row) == pytest.approx(1, abs=1e-5)


def test_padding_does_not_change_the_result(tiny_model):
    short, long = "Bonne nuit", "The meeting starts at 3 pm in room 12. " * 5
    alone = tiny_model.predict_probabilities([short])[0]
    in_batch = tiny_model.predict_probabilities([short, long])[0]
    assert in_batch == pytest.approx(alone, abs=1e-5)


def test_longest_accepted_input_runs_and_the_next_one_fails(tiny_model):
    def text_with(tokens):
        text = "a" * tokens
        while tiny_model.count_tokens(text) > tokens:
            text = text[:-1]
        return text

    longest = text_with(tiny_model.max_tokens)
    assert tiny_model.count_tokens(longest) == tiny_model.max_tokens
    assert len(tiny_model.predict_probabilities([longest])) == 1
    with pytest.raises(InferenceError):
        tiny_model.predict_probabilities([longest + "a" * 10])


def test_inference_is_deterministic_and_in_eval_mode(tiny_model):
    assert not tiny_model.network.training
    first = tiny_model.predict_probabilities(["Bonne nuit"])
    assert tiny_model.predict_probabilities(["Bonne nuit"]) == first


def test_missing_model_raises_a_clear_error(tmp_path):
    with pytest.raises(ModelUnavailableError):
        SentimentModel.load(str(tmp_path / "absent"))


def test_corrupted_weights_raise_a_clear_error(tiny_model_dir, tmp_path):
    for name in ("config.json", "sentencepiece.bpe.model", "special_tokens_map.json"):
        (tmp_path / name).write_bytes((tiny_model_dir / name).read_bytes())
    (tmp_path / "pytorch_model.bin").write_bytes(b"corrompu")
    with pytest.raises(ModelUnavailableError):
        SentimentModel.load(str(tmp_path))


def test_runtime_failure_becomes_an_inference_error(tiny_model, monkeypatch):
    def fail(**_):
        raise RuntimeError("mémoire insuffisante")

    monkeypatch.setattr(torch.nn.Module, "__call__", lambda self, *a, **k: fail())
    with pytest.raises(InferenceError):
        tiny_model.predict_probabilities(["Bonne nuit"])
