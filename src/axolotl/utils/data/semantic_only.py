"""Dataset builder for Kanade `type: semantic-only` TTS training.

This path deliberately reuses the dynamic inline-reading prompt and runtime
ruby-dropout implementation while fixing the audio contract to semantic IDs.
It never interprets or emits global token IDs.
"""

from __future__ import annotations

from numbers import Integral
from typing import Any

from datasets import Dataset
from transformers import PreTrainedTokenizer

from axolotl.utils.data.dynamic_inline_reading_text import (
    _resolve_dynamic_ruby_dropout_config,
    build_dynamic_inline_reading_text_example,
    build_dynamic_inline_reading_text_training_row,
)
from axolotl.utils.data.tts_shared import (
    SEMANTIC_VOCAB_SIZE,
    _validate_semantic_only_tokens,
)
from axolotl.utils.dict import DictDefault

DEFAULT_SEMANTIC_COLUMN = "semantic_tokens"
DEFAULT_SEMANTIC_LENGTH_COLUMN = "semantic_length"
_SEMANTIC_BOUNDARY_TOKENS = (
    "<|start_semantic_token|>",
    "<|end_semantic_token|>",
)


def prepare_semantic_only_dataset(
    dataset: Dataset,
    dataset_config: DictDefault,
    tokenizer: PreTrainedTokenizer,
    process_count: int | None = None,
    keep_in_memory: bool = False,
) -> Dataset:
    """Convert raw text plus semantic IDs into supervised TTS rows."""
    text_column = dataset_config.get("text_columns", "text")
    audio_column = dataset_config.get("audio_column", DEFAULT_SEMANTIC_COLUMN)
    drop_empty = dataset_config.get("drop_empty", True)
    no_space = dataset_config.get("no_space", True)
    (
        ruby_dropout_scheduler,
        ruby_dropout_start_prob,
        ruby_dropout_end_prob,
    ) = _resolve_dynamic_ruby_dropout_config(dataset_config)

    if not isinstance(text_column, str):
        raise TypeError(
            "`type: semantic-only` requires `text_columns` to name one string column."
        )
    for column in (text_column, audio_column):
        if column not in dataset.column_names:
            raise ValueError(
                f"`type: semantic-only` requires column {column!r}; "
                f"available columns are {dataset.column_names}."
            )

    validate_semantic_only_tokenizer(tokenizer)

    def _should_keep(example: dict[str, Any]) -> bool:
        text_value = example[text_column]
        audio_value = example[audio_column]
        if text_value is None or audio_value is None:
            return False
        return len(text_value) > 0 and len(audio_value) > 0

    if drop_empty:
        dataset = dataset.filter(
            _should_keep,
            num_proc=process_count,
            desc="Filtering semantic-only TTS rows",
        )

    return dataset.map(
        lambda example: build_semantic_only_training_row(
            tokenizer=tokenizer,
            text=example[text_column],
            semantic_tokens=example[audio_column],
            semantic_length=example.get(DEFAULT_SEMANTIC_LENGTH_COLUMN),
            no_space=no_space,
            ruby_dropout_scheduler=ruby_dropout_scheduler,
            ruby_dropout_start_prob=ruby_dropout_start_prob,
            ruby_dropout_end_prob=ruby_dropout_end_prob,
        ),
        num_proc=process_count,
        remove_columns=list(dataset.column_names),
        keep_in_memory=keep_in_memory,
        desc="Tokenizing semantic-only TTS dataset",
    )


def build_semantic_only_training_row(
    tokenizer: PreTrainedTokenizer,
    text: str,
    semantic_tokens: list[int],
    semantic_length: int | None = None,
    no_space: bool = False,
    ruby_dropout_scheduler: str | None = None,
    ruby_dropout_start_prob: float = 0.0,
    ruby_dropout_end_prob: float = 0.0,
) -> dict[str, Any]:
    """Build the saved worst-case row and dynamic ruby metadata."""
    semantic_tokens = validate_semantic_only_row(
        text=text,
        semantic_tokens=semantic_tokens,
        semantic_length=semantic_length,
    )
    return build_dynamic_inline_reading_text_training_row(
        tokenizer=tokenizer,
        text=text,
        audio_tokens=semantic_tokens,
        no_space=no_space,
        ruby_dropout_scheduler=ruby_dropout_scheduler,
        ruby_dropout_start_prob=ruby_dropout_start_prob,
        ruby_dropout_end_prob=ruby_dropout_end_prob,
    )


def build_semantic_only_example(
    tokenizer: PreTrainedTokenizer,
    text: str,
    semantic_tokens: list[int],
    semantic_length: int | None = None,
    no_space: bool = False,
    ruby_dropout_prob: float = 0.0,
) -> dict[str, list[int]]:
    """Build one semantic-only TTS sample without runtime metadata."""
    semantic_tokens = validate_semantic_only_row(
        text=text,
        semantic_tokens=semantic_tokens,
        semantic_length=semantic_length,
    )
    return build_dynamic_inline_reading_text_example(
        tokenizer=tokenizer,
        text=text,
        audio_tokens=semantic_tokens,
        no_space=no_space,
        ruby_dropout_prob=ruby_dropout_prob,
    )


def validate_semantic_only_row(
    *,
    text: str,
    semantic_tokens: list[int],
    semantic_length: int | None,
) -> list[int]:
    """Validate text, ID range, and the optional encoder QA length column."""
    if not isinstance(text, str):
        raise TypeError(
            f"Semantic-only text must be a string, got {type(text).__name__}."
        )
    if not text:
        raise ValueError("Semantic-only text must not be empty.")

    normalized = _validate_semantic_only_tokens(semantic_tokens)
    if semantic_length is not None:
        if isinstance(semantic_length, bool) or not isinstance(
            semantic_length, Integral
        ):
            raise TypeError("`semantic_length` must be an integer when present.")
        if int(semantic_length) != len(normalized):
            raise ValueError(
                "`semantic_length` does not match the semantic token sequence: "
                f"declared={int(semantic_length)}, actual={len(normalized)}."
            )
    return normalized


def validate_semantic_only_tokenizer(tokenizer: PreTrainedTokenizer) -> None:
    """Fail before dataset mapping when Kanade semantic tokens are unavailable."""
    vocabulary = tokenizer.get_vocab()
    required_tokens = [*_SEMANTIC_BOUNDARY_TOKENS]
    required_tokens.extend(
        f"<|semantic_{index}|>" for index in range(SEMANTIC_VOCAB_SIZE)
    )
    missing = [token for token in required_tokens if token not in vocabulary]
    if missing:
        preview = ", ".join(missing[:5])
        raise ValueError(
            "Tokenizer is missing registered tokens required by `type: semantic-only`: "
            f"{preview}{' ...' if len(missing) > 5 else ''}"
        )
