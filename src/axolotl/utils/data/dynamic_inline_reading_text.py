"""Runtime inline-reading helpers used by `type: semantic-only` datasets."""

from __future__ import annotations

import math
from multiprocessing import Value
import random
from collections.abc import Callable, Sequence
from typing import Any

from datasets import Dataset
from furigana_spans import AnalyzerConfig, RubyAnalyzer
from transformers import PreTrainedTokenizer
from transformers.trainer_callback import TrainerCallback

from axolotl.utils.data.tts_shared import build_audio_ids
from axolotl.utils.dict import DictDefault

_RUBY_ANALYZER = None

_META_PREFIX = "__dynamic_inline_reading_text_"
_META_ENABLED = f"{_META_PREFIX}enabled"
_META_TEXT = f"{_META_PREFIX}text"
_META_AUDIO_TOKENS = f"{_META_PREFIX}audio_tokens"
_META_NO_SPACE = f"{_META_PREFIX}no_space"
_META_RUBY_DROPOUT_SCHEDULER = f"{_META_PREFIX}ruby_dropout_scheduler"
_META_RUBY_DROPOUT_START_PROB = f"{_META_PREFIX}ruby_dropout_start_prob"
_META_RUBY_DROPOUT_END_PROB = f"{_META_PREFIX}ruby_dropout_end_prob"
_META_COLUMNS = {
    _META_ENABLED,
    _META_TEXT,
    _META_AUDIO_TOKENS,
    _META_NO_SPACE,
    _META_RUBY_DROPOUT_SCHEDULER,
    _META_RUBY_DROPOUT_START_PROB,
    _META_RUBY_DROPOUT_END_PROB,
}


class DynamicInlineReadingTextSchedulerCallback(TrainerCallback):
    """Keep the runtime dataset aligned with trainer step progress."""

    def __init__(self, dataset: "DynamicInlineReadingTextRuntimeDataset"):
        self.dataset = dataset

    def on_train_begin(self, args, state, control, **kwargs):
        del args, control, kwargs
        self.dataset.set_training_progress(
            current_step=state.global_step,
            max_steps=max(int(getattr(state, "max_steps", 0) or 0), 1),
        )

    def on_step_end(self, args, state, control, **kwargs):
        del args, control, kwargs
        self.dataset.set_training_progress(
            current_step=state.global_step,
            max_steps=max(int(getattr(state, "max_steps", 0) or 0), 1),
        )


class DynamicInlineReadingTextRuntimeDataset:
    """Dataset wrapper that keeps worst-case packing lengths but retokenizes rows at read time."""

    def __init__(
        self,
        dataset: Dataset,
        tokenizer: PreTrainedTokenizer,
        column_names: list[str] | None = None,
        current_step_ref=None,
        max_steps_ref=None,
    ):
        self.dataset = dataset
        self.tokenizer = tokenizer
        self._column_names = column_names or [
            column for column in dataset.column_names if column not in _META_COLUMNS
        ]
        self._current_step_ref = current_step_ref or Value("q", 0)
        self._max_steps_ref = max_steps_ref or Value("q", 1)
        self._ruby_dropout_schedule: tuple[str | None, float, float] | None = None
        self._ruby_dropout_schedule_loaded = False

    @property
    def column_names(self) -> list[str]:
        return self._column_names

    @property
    def features(self):
        return self.dataset.features

    def __len__(self) -> int:
        return len(self.dataset)

    def remove_columns(
        self, column_names: str | Sequence[str]
    ) -> DynamicInlineReadingTextRuntimeDataset:
        if isinstance(column_names, str):
            columns_to_remove = {column_names}
        else:
            columns_to_remove = set(column_names)
        return DynamicInlineReadingTextRuntimeDataset(
            dataset=self.dataset,
            tokenizer=self.tokenizer,
            column_names=[
                column
                for column in self._column_names
                if column not in columns_to_remove
            ],
            current_step_ref=self._current_step_ref,
            max_steps_ref=self._max_steps_ref,
        )

    def set_training_progress(self, current_step: int, max_steps: int) -> None:
        self._current_step_ref.value = max(int(current_step), 0)
        self._max_steps_ref.value = max(int(max_steps), 1)

    def get_trainer_callbacks(self) -> list[TrainerCallback]:
        return [DynamicInlineReadingTextSchedulerCallback(self)]

    def get_trainer_log_metrics(self) -> dict[str, float]:
        """Return metrics that should be attached to trainer logs."""
        schedule = self._get_ruby_dropout_schedule()
        if schedule is None:
            return {}

        scheduler, start_prob, end_prob = schedule
        ruby_dropout_prob = _compute_ruby_dropout_prob(
            scheduler=scheduler,
            start_prob=start_prob,
            end_prob=end_prob,
            current_step=self._current_step_ref.value,
            max_steps=self._max_steps_ref.value,
        )
        return {"ruby_dropout_prob": float(ruby_dropout_prob)}

    def __getitem__(self, key):
        if isinstance(key, str):
            return self.dataset[key]
        if isinstance(key, slice):
            return [
                self._materialize_row(index)
                for index in range(*key.indices(len(self.dataset)))
            ]
        if isinstance(key, Sequence) and not isinstance(key, (str, bytes, bytearray)):
            return [self._materialize_row(int(index)) for index in key]
        return self._materialize_row(int(key))

    def __getitems__(self, keys: Sequence[int]) -> list[dict[str, Any]]:
        return [self._materialize_row(int(index)) for index in keys]

    def _materialize_row(self, index: int) -> dict[str, Any]:
        row = self.dataset[index]
        if not row.get(_META_ENABLED):
            return {
                column: row[column] for column in self._column_names if column in row
            }

        ruby_dropout_start_prob = float(row.get(_META_RUBY_DROPOUT_START_PROB) or 0.0)
        ruby_dropout_end_prob = float(row.get(_META_RUBY_DROPOUT_END_PROB) or 0.0)
        if ruby_dropout_start_prob <= 0.0 and ruby_dropout_end_prob <= 0.0:
            return {
                column: row[column] for column in self._column_names if column in row
            }

        effective_ruby_dropout_prob = _compute_ruby_dropout_prob(
            scheduler=row.get(_META_RUBY_DROPOUT_SCHEDULER),
            start_prob=ruby_dropout_start_prob,
            end_prob=ruby_dropout_end_prob,
            current_step=self._current_step_ref.value,
            max_steps=self._max_steps_ref.value,
        )
        rebuilt = build_dynamic_inline_reading_text_example(
            tokenizer=self.tokenizer,
            text=row[_META_TEXT],
            audio_tokens=row[_META_AUDIO_TOKENS],
            no_space=bool(row[_META_NO_SPACE]),
            ruby_dropout_prob=effective_ruby_dropout_prob,
            stochastic_ruby_dropout=True,
            rng=random.random,
        )

        rebuilt_row = dict(row)
        rebuilt_row.update(rebuilt)
        if "position_ids" in self._column_names and "position_ids" in row:
            rebuilt_row["position_ids"] = list(range(len(rebuilt["input_ids"])))

        return {
            column: rebuilt_row[column]
            for column in self._column_names
            if column in rebuilt_row
        }

    def _get_ruby_dropout_schedule(self) -> tuple[str | None, float, float] | None:
        """Load the representative dynamic-ruby schedule from the wrapped dataset."""
        if self._ruby_dropout_schedule_loaded:
            return self._ruby_dropout_schedule

        self._ruby_dropout_schedule_loaded = True
        if _META_ENABLED not in self.dataset.column_names:
            return None

        for index, enabled in enumerate(self.dataset[_META_ENABLED]):
            if not enabled:
                continue

            row = self.dataset[index]
            if not row.get(_META_ENABLED):
                continue

            self._ruby_dropout_schedule = (
                row.get(_META_RUBY_DROPOUT_SCHEDULER),
                float(row.get(_META_RUBY_DROPOUT_START_PROB) or 0.0),
                float(row.get(_META_RUBY_DROPOUT_END_PROB) or 0.0),
            )
            break

        return self._ruby_dropout_schedule


def wrap_dynamic_inline_reading_text_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
) -> Dataset | DynamicInlineReadingTextRuntimeDataset:
    """Wrap a prepared dataset so dynamic rows are retokenized at access time."""
    if _META_ENABLED not in dataset.column_names:
        return dataset
    return DynamicInlineReadingTextRuntimeDataset(dataset=dataset, tokenizer=tokenizer)


def build_dynamic_inline_reading_text_training_row(
    tokenizer: PreTrainedTokenizer,
    text: str,
    audio_tokens: list[int],
    no_space: bool = False,
    ruby_dropout_scheduler: str | None = None,
    ruby_dropout_start_prob: float = 0.0,
    ruby_dropout_end_prob: float = 0.0,
) -> dict[str, Any]:
    """Build the saved worst-case row and attach runtime metadata."""
    sample = build_dynamic_inline_reading_text_example(
        tokenizer=tokenizer,
        text=text,
        audio_tokens=audio_tokens,
        no_space=no_space,
        ruby_dropout_prob=0.0,
    )
    sample.update(
        {
            _META_ENABLED: True,
            _META_TEXT: text,
            _META_AUDIO_TOKENS: audio_tokens,
            _META_NO_SPACE: no_space,
            _META_RUBY_DROPOUT_SCHEDULER: ruby_dropout_scheduler,
            _META_RUBY_DROPOUT_START_PROB: ruby_dropout_start_prob,
            _META_RUBY_DROPOUT_END_PROB: ruby_dropout_end_prob,
        }
    )
    return sample


def build_dynamic_inline_reading_text_example(
    tokenizer: PreTrainedTokenizer,
    text: str,
    audio_tokens: list[int],
    no_space: bool = False,
    ruby_dropout_prob: float = 0.0,
    stochastic_ruby_dropout: bool = False,
    rng: Callable[[], float] | None = None,
) -> dict[str, list[int]]:
    """Build a single pre-tokenized dynamic inline-reading TTS sample."""
    prompt_text = build_inline_reading_prompt_text(
        text,
        no_space=no_space,
        ruby_dropout_prob=ruby_dropout_prob,
        stochastic_ruby_dropout=stochastic_ruby_dropout,
        rng=rng,
    )
    prompt_ids = build_prompt_ids(tokenizer, prompt_text)
    audio_ids = build_audio_ids(
        tokenizer=tokenizer,
        raw_audio_tokens=audio_tokens,
        no_space=no_space,
    )

    input_ids = prompt_ids + audio_ids
    attention_mask = [1] * len(input_ids)
    labels = ([-100] * len(prompt_ids)) + audio_ids
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def build_prompt_ids(
    tokenizer: PreTrainedTokenizer,
    text: str,
) -> list[int]:
    """Tokenize the text side with the tokenizer chat template."""
    prompt = [{"role": "user", "content": text}]
    tokenized = tokenizer.apply_chat_template(
        prompt,
        tokenize=True,
        add_generation_prompt=True,
    )
    return tokenized["input_ids"]


def build_inline_reading_prompt_text(
    text: str,
    no_space: bool = False,
    ruby_dropout_prob: float = 0.0,
    stochastic_ruby_dropout: bool = False,
    rng: Callable[[], float] | None = None,
) -> str:
    """Render prompt text in the inline `reading[surface]` format."""
    del no_space
    return _build_inline_ruby_text(
        text,
        ruby_dropout_prob=ruby_dropout_prob,
        stochastic_ruby_dropout=stochastic_ruby_dropout,
        rng=rng,
    )


def _build_inline_ruby_text(
    text: str,
    ruby_dropout_prob: float = 0.0,
    stochastic_ruby_dropout: bool = False,
    rng: Callable[[], float] | None = None,
) -> str:
    """Render inline ruby text in the `reading[surface]` format."""
    analysis = _get_ruby_analyzer().analyze(text)
    parts: list[str] = []
    cursor = 0
    random_fn = rng or random.random

    for span in analysis.spans:
        start = getattr(span, "start", None)
        end = getattr(span, "end", None)
        reading = getattr(span, "reading", None)

        if not isinstance(start, int) or not isinstance(end, int):
            continue
        if start < cursor or start < 0 or end > len(text) or end <= start:
            continue

        parts.append(text[cursor:start])
        surface = text[start:end]
        if reading and not _should_drop_dynamic_ruby_span(
            ruby_dropout_prob=ruby_dropout_prob,
            stochastic_ruby_dropout=stochastic_ruby_dropout,
            rng=random_fn,
        ):
            parts.append(f"{reading}[{surface}]")
        else:
            parts.append(surface)
        cursor = end

    parts.append(text[cursor:])
    return "".join(parts)


def _resolve_dynamic_ruby_dropout_config(
    dataset_config: DictDefault,
) -> tuple[str | None, float, float]:
    """Normalize dynamic ruby-dropout config, keeping legacy support."""
    scheduler = dataset_config.get("ruby_dropout_scheduler")
    legacy_prob = dataset_config.get("ruby_dropout_prob")
    start_prob = dataset_config.get("ruby_dropout_start_prob")
    end_prob = dataset_config.get("ruby_dropout_end_prob")

    if scheduler and scheduler != "cosine":
        raise ValueError(
            "`ruby_dropout_scheduler` for `type: semantic-only` must be `cosine`."
        )

    if start_prob is None and end_prob is None:
        resolved_prob = float(legacy_prob or 0.0)
        _validate_ruby_dropout_prob(
            field_name="ruby_dropout_prob", ruby_dropout_prob=resolved_prob
        )
        return None, resolved_prob, resolved_prob

    if start_prob is None:
        start_prob = legacy_prob if legacy_prob is not None else end_prob
    if end_prob is None:
        end_prob = legacy_prob if legacy_prob is not None else start_prob

    resolved_start_prob = float(start_prob or 0.0)
    resolved_end_prob = float(end_prob or 0.0)
    _validate_ruby_dropout_prob(
        field_name="ruby_dropout_start_prob",
        ruby_dropout_prob=resolved_start_prob,
    )
    _validate_ruby_dropout_prob(
        field_name="ruby_dropout_end_prob",
        ruby_dropout_prob=resolved_end_prob,
    )
    return scheduler or "cosine", resolved_start_prob, resolved_end_prob


def _validate_ruby_dropout_prob(field_name: str, ruby_dropout_prob: float) -> None:
    if not 0.0 <= ruby_dropout_prob <= 1.0:
        raise ValueError(f"`{field_name}` must be between 0.0 and 1.0.")


def _compute_ruby_dropout_prob(
    scheduler: str | None,
    start_prob: float,
    end_prob: float,
    current_step: int,
    max_steps: int,
) -> float:
    """Compute the effective ruby dropout probability for the current training step."""
    if start_prob == end_prob:
        return start_prob
    if scheduler in {None, ""}:
        return start_prob
    if scheduler != "cosine":
        raise ValueError(f"Unsupported ruby dropout scheduler: {scheduler}")

    if max_steps <= 1:
        return start_prob

    clamped_step = min(max(current_step, 0), max_steps - 1)
    progress = clamped_step / float(max_steps - 1)
    cosine_weight = (1.0 - math.cos(math.pi * progress)) * 0.5
    return start_prob + ((end_prob - start_prob) * cosine_weight)


def _should_drop_dynamic_ruby_span(
    ruby_dropout_prob: float,
    stochastic_ruby_dropout: bool,
    rng: Callable[[], float],
) -> bool:
    """Decide whether to drop a ruby span for the dynamic inline-reading path."""
    if ruby_dropout_prob <= 0.0:
        return False
    if ruby_dropout_prob >= 1.0:
        return True
    if stochastic_ruby_dropout:
        return rng() < ruby_dropout_prob
    return False


def _get_ruby_analyzer():
    """Create one analyzer per process to avoid repeated Sudachi initialization."""
    global _RUBY_ANALYZER

    if _RUBY_ANALYZER is None:
        config = AnalyzerConfig(
            dictionary="core",
            split_mode="C",
            reading_script="hiragana",
        )
        _RUBY_ANALYZER = RubyAnalyzer(config)

    return _RUBY_ANALYZER
