"""Structure des réponses, puis appels HTTP réels sur un serveur Gradio local."""

import json
import urllib.request

import pytest
from gradio_client import Client
from gradio_client.exceptions import AppError

from src.api import SentimentAPI
from src.errors import ModelUnavailableError
from src.interface import build_interface
from tests.conftest import MODEL_DETAILS


@pytest.fixture
def server(api):
    demo = build_interface(api)
    _, url, _ = demo.launch(prevent_thread_lock=True, quiet=True, ssr_mode=False)
    yield url
    demo.close()


@pytest.fixture
def client(server):
    return Client(server, verbose=False)


def test_prediction_structure(api):
    result = api.predict("good app")
    assert set(result) == {
        "text",
        "sentiment",
        "confidence",
        "probabilities",
        "processing_time_ms",
    }
    assert result["processing_time_ms"] >= 0
    json.dumps(result)


def test_batch_structure(api):
    result = api.predict_batch(["good", " "])
    assert (result["count"], result["succeeded"], result["failed"]) == (2, 1, 1)
    assert result["results"][1] == {
        "text": " ",
        "error": {"code": "EMPTY_TEXT", "message": "The text is empty.", "details": {}},
    }
    json.dumps(result)


def test_unavailable_model():
    api = SentimentAPI(None, {"model_id": "fake/model", "max_batch_items": 5})
    assert api.model_info()["available"] is False
    with pytest.raises(ModelUnavailableError):
        api.predict("good")
    build_interface(api)  # l'interface doit démarrer malgré tout


def test_only_documented_endpoints_are_public(client):
    endpoints = client.view_api(return_format="dict")["named_endpoints"]
    assert set(endpoints) == {"/predict", "/predict_batch", "/model_info"}


def test_http_endpoints(client):
    single = client.predict(text="good app", api_name="/predict")
    assert single["sentiment"] == "positive"
    assert single["probabilities"] == {"negative": 0.05, "neutral": 0.15, "positive": 0.8}
    batch = client.predict(texts=["good", "bad"], api_name="/predict_batch")
    assert [item["sentiment"] for item in batch["results"]] == ["positive", "negative"]
    assert client.predict(api_name="/model_info") == {"available": True, **MODEL_DETAILS}


@pytest.mark.parametrize(
    ("endpoint", "arguments", "code"),
    [
        ("/predict", {"text": "  "}, "EMPTY_TEXT"),
        ("/predict", {"text": "a" * 101}, "TEXT_TOO_LONG"),
        ("/predict_batch", {"texts": []}, "INVALID_BATCH"),
        ("/predict_batch", {"texts": ["a"] * 6}, "BATCH_TOO_LARGE"),
    ],
)
def test_http_errors_carry_a_stable_code(client, endpoint, arguments, code):
    with pytest.raises(AppError, match=code):
        client.predict(**arguments, api_name=endpoint)


def test_unexpected_errors_do_not_leak_details(api, client, monkeypatch):
    def crash(_):
        raise RuntimeError("chemin/secret")

    monkeypatch.setattr(api, "predict", crash)
    with pytest.raises(AppError, match="TECHNICAL_ERROR") as caught:
        client.predict(text="good", api_name="/predict")
    assert "secret" not in str(caught.value)


def test_rest_call_with_named_json_body(server):
    """Le corps JSON documenté dans le README : {"text": "..."}."""
    base = f"{server.rstrip('/')}/gradio_api/call"
    request = urllib.request.Request(
        f"{base}/v2/predict",
        data=json.dumps({"text": "good app"}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request) as response:
        event_id = json.load(response)["event_id"]
    with urllib.request.urlopen(f"{base}/predict/{event_id}") as response:
        stream = response.read().decode()
    assert "event: complete" in stream
    data = next(line[6:] for line in stream.splitlines() if line.startswith("data: "))
    assert json.loads(data)[0]["sentiment"] == "positive"
