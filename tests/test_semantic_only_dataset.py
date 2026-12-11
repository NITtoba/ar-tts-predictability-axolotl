"""Focused tests for the `type: semantic-only` TTS dataset path."""

import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
from datasets import Dataset

from axolotl.utils.config import validate_config
from axolotl.utils.data.dynamic_inline_reading_text import (
    _META_AUDIO_TOKENS,
    _META_ENABLED,
    wrap_dynamic_inline_reading_text_dataset,
)
from axolotl.utils.data.semantic_only import (
    build_semantic_only_example,
    prepare_semantic_only_dataset,
)
from axolotl.utils.data.sft import _load_tokenized_prepared_datasets
from axolotl.utils.data.tts_shared import SEMANTIC_VOCAB_SIZE
from axolotl.utils.dict import DictDefault
from axolotl.utils.schemas.datasets import SFTDataset


class _RubySpan:
    def __init__(self, surface, reading, start, end):
        self.surface = surface
        self.reading = reading
        self.start = start
        self.end = end


class _RubyAnalysis:
    spans = [
        _RubySpan("今日", "きょう", 0, 2),
        _RubySpan("日本橋", "にほんばし", 3, 6),
    ]


class _RubyAnalyzer:
    def analyze(self, text):
        assert text == "今日は日本橋にいる"
        return _RubyAnalysis()


def _add_semantic_tokens(tokenizer):
    tokenizer.add_tokens(
        ["<|start_semantic_token|>", "<|end_semantic_token|>"]
        + [f"<|semantic_{index}|>" for index in range(SEMANTIC_VOCAB_SIZE)]
    )
    return tokenizer


@pytest.fixture
def semantic_tokenizer(tokenizer_huggyllama_w_special_tokens):
    return _add_semantic_tokens(tokenizer_huggyllama_w_special_tokens)


def _semantic_config(**overrides):
    values = {
        "type": "semantic-only",
        "text_columns": "text",
        "audio_column": "semantic_tokens",
        "drop_empty": True,
        "no_space": True,
        "ruby_dropout_scheduler": "cosine",
        "ruby_dropout_start_prob": 1.0,
        "ruby_dropout_end_prob": 0.0,
    }
    values.update(overrides)
    return DictDefault(values)


def test_semantic_only_supervises_only_semantic_section(semantic_tokenizer):
    semantic_tokens = [0, 7, SEMANTIC_VOCAB_SIZE - 1]
    with patch(
        "axolotl.utils.data.dynamic_inline_reading_text._get_ruby_analyzer",
        return_value=_RubyAnalyzer(),
    ):
        example = build_semantic_only_example(
            tokenizer=semantic_tokenizer,
            text="今日は日本橋にいる",
            semantic_tokens=semantic_tokens,
            semantic_length=len(semantic_tokens),
            no_space=True,
        )

    expected_audio_ids = [
        semantic_tokenizer.convert_tokens_to_ids("<|start_semantic_token|>"),
        *(
            semantic_tokenizer.convert_tokens_to_ids(f"<|semantic_{index}|>")
            for index in semantic_tokens
        ),
        semantic_tokenizer.convert_tokens_to_ids("<|end_semantic_token|>"),
        semantic_tokenizer.eos_token_id,
    ]
    prompt_length = len(example["input_ids"]) - len(expected_audio_ids)

    assert example["input_ids"][-len(expected_audio_ids) :] == expected_audio_ids
    assert example["labels"][:prompt_length] == [-100] * prompt_length
    assert example["labels"][prompt_length:] == expected_audio_ids
    assert example["attention_mask"] == [1] * len(example["input_ids"])


@pytest.mark.parametrize(
    ("tokens", "declared_length", "message"),
    [
        ([SEMANTIC_VOCAB_SIZE], 1, "must be in"),
        ([0, 1], 1, "does not match"),
    ],
)
def test_semantic_only_rejects_invalid_encoder_rows(
    semantic_tokenizer,
    tokens,
    declared_length,
    message,
):
    with pytest.raises((TypeError, ValueError), match=message):
        build_semantic_only_example(
            tokenizer=semantic_tokenizer,
            text="今日は日本橋にいる",
            semantic_tokens=tokens,
            semantic_length=declared_length,
        )


def test_semantic_only_keeps_dynamic_ruby_runtime_without_global_tokens(
    semantic_tokenizer,
):
    semantic_tokens = [0, 1, 2, 3]
    raw_dataset = Dataset.from_list(
        [
            {
                "text": "今日は日本橋にいる",
                "semantic_tokens": semantic_tokens,
                "semantic_length": len(semantic_tokens),
            }
        ]
    )
    with patch(
        "axolotl.utils.data.dynamic_inline_reading_text._get_ruby_analyzer",
        return_value=_RubyAnalyzer(),
    ):
        prepared = prepare_semantic_only_dataset(
            dataset=raw_dataset,
            dataset_config=_semantic_config(),
            tokenizer=semantic_tokenizer,
            process_count=1,
        )

    assert prepared[0][_META_ENABLED] is True
    assert prepared[0][_META_AUDIO_TOKENS] == semantic_tokens
    assert not any(key.endswith("codec") for key in prepared.column_names)
    wrapped = wrap_dynamic_inline_reading_text_dataset(prepared, semantic_tokenizer)

    with patch(
        "axolotl.utils.data.dynamic_inline_reading_text._get_ruby_analyzer",
        return_value=_RubyAnalyzer(),
    ):
        wrapped.set_training_progress(current_step=0, max_steps=5)
        early = wrapped[0]
        wrapped.set_training_progress(current_step=4, max_steps=5)
        late = wrapped[0]

    assert len(early["input_ids"]) < len(late["input_ids"])
    assert [value for value in early["labels"] if value != -100] == [
        value for value in late["labels"] if value != -100
    ]


def test_semantic_only_dispatch_loads_save_to_disk_dataset(semantic_tokenizer):
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        dataset_path = root / "semantic-dataset"
        prepared_path = root / "prepared"
        Dataset.from_list(
            [
                {
                    "text": "今日は日本橋にいる",
                    "semantic_tokens": [0, 1, 2],
                    "semantic_length": 3,
                }
            ]
        ).save_to_disk(str(dataset_path))
        cfg = DictDefault(
            {
                "tokenizer_config": "huggyllama/llama-7b",
                "sequence_len": 4096,
                "datasets": [
                    {
                        "path": str(dataset_path),
                        "type": "semantic-only",
                        "text_columns": "text",
                    }
                ],
                "dataset_num_proc": 1,
            }
        )

        with (
            patch(
                "axolotl.utils.data.dynamic_inline_reading_text._get_ruby_analyzer",
                return_value=_RubyAnalyzer(),
            ),
            patch(
                "axolotl.common.const.DEFAULT_DATASET_PREPARED_PATH",
                str(prepared_path),
            ),
        ):
            dataset, _ = _load_tokenized_prepared_datasets(semantic_tokenizer, cfg)

        assert len(dataset) == 1
        assert dataset[0][_META_AUDIO_TOKENS] == [0, 1, 2]
        assert not any(key.endswith("codec") for key in dataset.column_names)


def test_semantic_only_dataset_config_keeps_fields():
    cfg = DictDefault(
        {
            "base_model": "TinyLlama/TinyLlama-1.1B-Chat-v0.6",
            "learning_rate": 0.000001,
            "micro_batch_size": 1,
            "gradient_accumulation_steps": 1,
            "datasets": [
                {
                    "path": "/tmp/semantic-dataset",
                    "type": "semantic-only",
                    "text_columns": "text",
                    "audio_column": "semantic_tokens",
                    "drop_empty": True,
                    "no_space": True,
                    "ruby_dropout_scheduler": "cosine",
                    "ruby_dropout_start_prob": 0.9,
                    "ruby_dropout_end_prob": 0.3,
                }
            ],
        }
    )

    checked = validate_config(cfg)
    dataset_config = checked.datasets[0]
    assert dataset_config.type == "semantic-only"
    assert dataset_config.text_columns == "text"
    assert dataset_config.audio_column == "semantic_tokens"
    assert "codec" not in SFTDataset.model_fields
    assert dataset_config.ruby_dropout_scheduler == "cosine"
    assert dataset_config.ruby_dropout_start_prob == pytest.approx(0.9)
    assert dataset_config.ruby_dropout_end_prob == pytest.approx(0.3)
