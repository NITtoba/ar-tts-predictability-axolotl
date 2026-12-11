"""Shared helpers for serializing TTS audio tokens."""

from __future__ import annotations

from numbers import Integral

from transformers import PreTrainedTokenizer

SEMANTIC_VOCAB_SIZE = 12_800


def build_audio_ids(
    tokenizer: PreTrainedTokenizer,
    raw_audio_tokens: list[int],
    no_space: bool = False,
) -> list[int]:
    """Serialize fixed Kanade semantic token IDs for the model."""
    sep = "" if no_space else " "

    semantic_ids = _validate_semantic_only_tokens(raw_audio_tokens)
    semantic_tokens = sep.join(
        f"<|semantic_{token_id}|>" for token_id in semantic_ids
    )
    audio_text = (
        f"<|start_semantic_token|>{sep}{semantic_tokens}{sep}<|end_semantic_token|>"
    )

    # 先端のBOSトークンを削除して、音声トークンのみを返す
    return tokenize_audio_string(tokenizer, audio_text)


def _validate_semantic_only_tokens(raw_audio_tokens: list[int]) -> list[int]:
    """Validate and normalize the fixed Kanade semantic ID contract."""
    if not raw_audio_tokens:
        raise ValueError("Semantic-only audio tokens must not be empty.")

    normalized = []
    for index, token_id in enumerate(raw_audio_tokens):
        if isinstance(token_id, bool) or not isinstance(token_id, Integral):
            raise TypeError(
                "Semantic-only audio token IDs must be integers; "
                f"row position {index} has {type(token_id).__name__}."
            )
        token_id = int(token_id)
        if not 0 <= token_id < SEMANTIC_VOCAB_SIZE:
            raise ValueError(
                f"Semantic-only audio token IDs must be in [0, {SEMANTIC_VOCAB_SIZE}); "
                f"row position {index} has {token_id}."
            )
        normalized.append(token_id)
    return normalized


def tokenize_audio_string(tokenizer: PreTrainedTokenizer, audio_text: str) -> list[int]:
    """Tokenize the serialized audio section and append EOS."""
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer must define `eos_token_id` for TTS dataset types.")

    input_ids = list(tokenizer(audio_text)["input_ids"])
    if (
        tokenizer.bos_token_id is not None
        and input_ids
        and input_ids[0] == tokenizer.bos_token_id
    ):
        input_ids = input_ids[1:]
    return input_ids + [tokenizer.eos_token_id]
