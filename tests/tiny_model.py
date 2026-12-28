"""Construit un XLM-RoBERTa miniature NON ENTRAÎNÉ, réservé aux tests hors ligne.

Le dossier obtenu contient les mêmes fichiers que le dépôt du modèle réel : config.json,
pytorch_model.bin, sentencepiece.bpe.model et special_tokens_map.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import sentencepiece
import torch
from transformers import XLMRobertaConfig, XLMRobertaForSequenceClassification

_CORPUS = [
    "J'adore cette application, elle est vraiment excellente !",
    "Ce service est vraiment mauvais et très décevant.",
    "Je suis allé à l'université aujourd'hui.",
    "I love this application, it is great.",
    "This service is really bad, I am disappointed.",
    "The meeting starts at 3 pm in room 12.",
    "Bonne nuit 😊 good night 😡 @user http",
]


def build_tiny_model(directory: Path) -> Path:
    corpus = directory / "corpus.txt"
    corpus.write_text("\n".join(_CORPUS * 20), encoding="utf-8")
    sentencepiece.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(directory / "sentencepiece.bpe"),
        vocab_size=120,
        hard_vocab_limit=False,
        minloglevel=2,
    )
    (directory / "special_tokens_map.json").write_text(
        json.dumps(
            {
                "bos_token": "<s>",
                "eos_token": "</s>",
                "unk_token": "<unk>",
                "sep_token": "</s>",
                "pad_token": "<pad>",
                "cls_token": "<s>",
                "mask_token": "<mask>",
            }
        )
    )
    torch.manual_seed(0)
    config = XLMRobertaConfig(
        vocab_size=200,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=514,
        type_vocab_size=1,
        id2label={0: "Negative", 1: "Neutral", 2: "Positive"},
        label2id={"Negative": 0, "Neutral": 1, "Positive": 2},
    )
    network = XLMRobertaForSequenceClassification(config)
    config.architectures = ["XLMRobertaForSequenceClassification"]
    config.save_pretrained(directory)
    torch.save(network.state_dict(), directory / "pytorch_model.bin")
    return directory
