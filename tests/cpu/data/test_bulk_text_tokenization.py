#!/usr/bin/env python3
"""A raw-text split encoded in bulk holds the per-document path's rows, and any encoder whose ids are not the
tokenizer's leaves the split to that path."""

from unittest import mock

import numpy as np
import pytest
from datasets import Dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from halo.data.preprocessed import tokenization
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.model_loading import tokenizer_backend
from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy, resolve_bulk_text_encoder

EOS = "<|end|>"
WORDS = [
    "the",
    "cat",
    "sat",
    "on",
    "a",
    "mat",
    "while",
    "12",
    "dogs",
    "ran",
    "past",
    "—",
    "naïve",
    "café",
    "漢字",
    "🚀",
    "it's",
]
# Empty, null and special-token documents among ordinary ones, one far over the length cap.
TEXTS = [
    "",
    *(" ".join(WORDS[i % len(WORDS) :] + WORDS[: i % 5]) for i in range(40)),
    None,
    f"before {EOS} after",
    " ".join(WORDS * 20),
    "  \n\t ",
    "",
]


@pytest.fixture(scope="module")
def tokenizer() -> PreTrainedTokenizerFast:
    """A byte-level BPE trained here, so no test needs a download."""
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    trainer = trainers.BpeTrainer(vocab_size=600, special_tokens=[EOS], initial_alphabet=alphabet)
    backend.train_from_iterator([text for text in TEXTS if text], trainer)
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token=EOS)


def _config(**knobs) -> PreprocessingConfig:
    return PreprocessingConfig(
        **{"model_name_or_path": "local", "mode": "text", "max_length": 32, "num_proc": 1} | knobs
    )


def _rows(dataset: Dataset, column: str = "input_ids") -> list[list[int]]:
    return [list(row) for row in dataset[column]]


@pytest.fixture(autouse=True)
def _private_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))


@pytest.mark.parametrize("append_eos", [True, False])
@pytest.mark.parametrize("pack", [True, False])
def test_bulk_rows_are_the_per_document_rows(tokenizer, monkeypatch, pack, append_eos):
    pytest.importorskip("gigatoken")
    source = Dataset.from_dict({"text": TEXTS, "labels": list(range(len(TEXTS)))})
    config = _config(pack_sequences=pack, append_eos=append_eos)
    with mock.patch.object(tokenization, "coordinated_filter", wraps=tokenization.coordinated_filter) as second_pass:
        bulk = tokenize_dataset(source, tokenizer, config)
        assert not second_pass.called, "the bulk path did not run"
        monkeypatch.setenv("HALO_BULK_TEXT_ENCODE", "0")
        per_document = tokenize_dataset(source, tokenizer, config)
        assert second_pass.called
    assert _rows(bulk) == _rows(per_document)
    assert bulk.features["input_ids"] == per_document.features["input_ids"]
    assert len(bulk) == len(TEXTS) - 3  # two empty documents and a null one
    # A packed artifact's mask is dropped by the pack, so the bulk path never writes it.
    if pack:
        assert bulk.column_names == ["input_ids"]
    else:
        assert max(map(len, _rows(bulk))) == config.max_length
        assert _rows(bulk, "attention_mask") == _rows(per_document, "attention_mask")
        assert bulk.features["attention_mask"] == per_document.features["attention_mask"]


def test_a_batch_whose_every_document_is_rejected_keeps_the_schema(tokenizer, monkeypatch):
    pytest.importorskip("gigatoken")
    monkeypatch.setattr(tokenization, "_BULK_TEXT_ROWS", 4)
    source = Dataset.from_dict({"text": [""] * 9 + ["the cat sat"]})
    tokenized = tokenize_dataset(source, tokenizer, _config())
    assert _rows(tokenized) == [[*tokenizer("the cat sat")["input_ids"], tokenizer.eos_token_id]]
    with pytest.raises(ValueError, match="was dropped during tokenization"):
        tokenize_dataset(Dataset.from_dict({"text": [""] * 9}), tokenizer, _config())


def test_ids_that_differ_on_the_corpus_fall_back(tokenizer):
    pytest.importorskip("gigatoken")
    encode = GigatokenTokenizerProxy.encode_documents

    def one_id_off(self, texts):
        ids, offsets = encode(self, texts)
        ids = np.array(ids)
        ids[-1] += 1
        return ids, offsets

    texts = [text for text in TEXTS if text]
    assert resolve_bulk_text_encoder(tokenizer, texts) is not None
    with mock.patch.object(GigatokenTokenizerProxy, "encode_documents", one_id_off):
        assert resolve_bulk_text_encoder(tokenizer, texts) is None


def test_no_encoder_leaves_the_split_to_the_per_document_path(tokenizer, monkeypatch):
    monkeypatch.setattr(tokenizer_backend, "gigatoken", None)
    assert resolve_bulk_text_encoder(tokenizer, ["the cat"]) is None
    monkeypatch.setattr(tokenizer_backend, "gigatoken", mock.Mock(Tokenizer=mock.Mock(side_effect=TypeError("no"))))
    assert resolve_bulk_text_encoder(tokenizer, ["the cat"]) is None
    tokenized = tokenize_dataset(Dataset.from_dict({"text": ["the cat"]}), tokenizer, _config())
    assert _rows(tokenized) == [[*tokenizer("the cat")["input_ids"], tokenizer.eos_token_id]]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
