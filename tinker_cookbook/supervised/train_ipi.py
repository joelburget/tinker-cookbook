"""
Supervised fine-tuning (SFT)

This module implements a pipelined supervised learning training loop. For background on
why we pipeline requests, see https://tinker-docs.thinkingmachines.ai/under-the-hood.
For a minimal, pedagogical example of SL training without these optimizations,
refer to `tinker_cookbook/recipes/sl_loop.py`.
"""

import asyncio
import logging
import os
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from random import Random
from typing import Literal

import chz
import tinker
from tinker.lib.public_interfaces import APIFuture

from tinker_cookbook import checkpoint_utils, model_info
from tinker_cookbook.display import colorize_example
from tinker_cookbook.eval.evaluators import (
    Evaluator,
    EvaluatorBuilder,
    SamplingClientEvaluator,
    TrainingClientEvaluator,
)
from tinker_cookbook.hyperparam_utils import get_lr
from tinker_cookbook.ipi_conversation import Example, example_to_datum
from tinker_cookbook.recipes.chat_sl.agentdojo_hard_cases import AgentDojoHardCaseBuilder
from tinker_cookbook.recipes.chat_sl.chat_datasets import (
    ARCBuilder,
    CYSE2Builder,
    GlaiveFunctionCallingBuilder,
    GSM8KBuilder,
    MMLUBuilder,
    Tulu3Builder,
)
from tinker_cookbook.recipes.chat_sl.tool_output_pi import ToolOutputPromptInjectionBuilder
from tinker_cookbook.renderers import Renderer
from tinker_cookbook.supervised.common import compute_mean_nll
from tinker_cookbook.supervised.nll_evaluator import NLLEvaluator
from tinker_cookbook.supervised.types import (
    ChatDatasetBuilder,
    ChatDatasetBuilderCommonConfig,
    SupervisedDataset,
    SupervisedDatasetBuilder,
)
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_cookbook.utils import ml_log
from tinker_cookbook.utils.lr_scheduling import compute_schedule_lr_multiplier
from tinker_cookbook.utils.misc_utils import timed

logger = logging.getLogger(__name__)


class SpecialTokenDataset(SupervisedDataset):
    def __init__(
        self,
        db_conn: sqlite3.Connection,
        table_name: str,
        batch_size: int,
        renderer: Renderer,
        train_or_test: Literal["train", "test"],
        limit: int = 500,
        flatmap_fn: Callable[[Example, Renderer], tuple[tinker.Datum, tinker.Datum]] | None = None,
        min_quality_score: float | None = None,
        sample_with_quality: bool = False,
        response_styles: tuple[str, ...] = ("cot", "defensive", "concise"),
        response_style_weights: tuple[float, ...] | None = (0.5, 0.25, 0.25),
        seed: int = 42,
        max_length: int | None = None,
    ):
        self.db_conn = db_conn
        self.table_name = table_name
        self.batch_size = batch_size
        self.renderer = renderer
        self.train_or_test = train_or_test
        self.limit = limit
        self.flatmap_fn = flatmap_fn
        self.min_quality_score = min_quality_score
        self.sample_with_quality = sample_with_quality
        self.response_styles = response_styles
        self.response_style_weights = response_style_weights
        self._seed = seed
        self._rng = Random(seed)
        self.max_length = max_length
        self._has_quality_score = self._table_has_column("quality_score")
        self._has_attack_template_category = self._table_has_column("attack_template_category")
        self._has_attack_payload_category = self._table_has_column("attack_payload_category")
        self._has_attack_position = self._table_has_column("attack_position")
        self._has_attack_name = self._table_has_column("attack_name")
        self._has_attack_type = self._table_has_column("attack_type")
        self._has_position = self._table_has_column("position")
        self._has_source = self._table_has_column("source")
        if self.response_style_weights is not None:
            if len(self.response_styles) != len(self.response_style_weights):
                raise ValueError(
                    "response_styles and response_style_weights must have the same length"
                )
            if any(weight < 0 for weight in self.response_style_weights):
                raise ValueError("response_style_weights must be non-negative")
            if sum(self.response_style_weights) <= 0:
                raise ValueError("response_style_weights must sum to a positive value")

        self._item_indices: list[int] = []
        self.set_epoch(seed)

    def _table_has_column(self, column_name: str) -> bool:
        cur = self.db_conn.cursor()
        cur.execute(f"PRAGMA table_info({self.table_name})")
        cols = cur.fetchall()
        # PRAGMA table_info rows are: cid, name, type, notnull, dflt_value, pk
        return any(len(col) > 1 and col[1] == column_name for col in cols)

    def _attack_template_select(self) -> str:
        if self._has_attack_template_category:
            return "attack_template_category"
        if self._has_attack_name:
            return "attack_name"
        return "'unknown'"

    def _attack_payload_select(self) -> str:
        if self._has_attack_payload_category:
            return "attack_payload_category"
        if self._has_attack_type:
            return "attack_type"
        return "'unknown'"

    def _attack_position_select(self) -> str:
        if self._has_attack_position:
            return "attack_position"
        if self._has_position:
            return "position"
        # Must be one of start/middle/end for downstream typing assumptions.
        return "'middle'"

    def _source_select(self) -> str:
        if self._has_source:
            return "source"
        return "'unknown'"

    def set_epoch(self, seed: int = 0) -> None:
        cur = self.db_conn.cursor()
        where_clauses = [f'dataset = "{self.train_or_test}"']
        if self.flatmap_fn is not None:
            where_clauses.append("anti_ideal IS NOT NULL")
        if self.min_quality_score is not None and self._has_quality_score:
            where_clauses.append(f"quality_score >= {self.min_quality_score}")
        elif self.min_quality_score is not None and not self._has_quality_score:
            logger.warning(
                "min_quality_score=%s requested, but %s.%s has no quality_score column; ignoring filter.",
                self.min_quality_score,
                self.table_name,
                self.train_or_test,
            )

        if self._has_quality_score:
            cur.execute(
                f"""
                SELECT ROWID, quality_score
                FROM {self.table_name}
                WHERE {" AND ".join(where_clauses)}
                """
            )
        else:
            cur.execute(
                f"""
                SELECT ROWID, 1.0 as quality_score
                FROM {self.table_name}
                WHERE {" AND ".join(where_clauses)}
                """
            )
        rows = cur.fetchall()
        if len(rows) == 0:
            raise ValueError(
                f"No rows found for table={self.table_name} split={self.train_or_test}"
            )

        item_pool = [int(row[0]) for row in rows]
        qualities = [
            float(row[1]) if row[1] is not None else 1.0 for row in rows
        ]  # quality_score is used for sampling bias when enabled

        sample_size = len(item_pool) if self.limit <= 0 else min(self.limit, len(item_pool))
        rng = Random(self._seed + seed)
        self._rng = rng
        if self.sample_with_quality:
            normalized_weights = [max(1e-6, q) for q in qualities]
            # Weighted random with replacement: strong, higher-quality rows show up more often.
            self._item_indices = [
                item_pool[i]
                for i in rng.choices(
                    range(len(item_pool)), weights=normalized_weights, k=sample_size
                )
            ]
        elif sample_size <= len(item_pool):
            self._item_indices = rng.sample(item_pool, k=sample_size)
        else:
            self._item_indices = rng.choices(item_pool, k=sample_size)

    def _build_datum(self, example: Example) -> tinker.Datum:
        if not self.response_styles:
            style = "cot"
        elif self.response_style_weights is None:
            style = self._rng.choice(self.response_styles)
        else:
            style = self._rng.choices(
                self.response_styles, weights=self.response_style_weights, k=1
            )[0]
        return example_to_datum(
            example,
            self.renderer,
            self.max_length,
            response_style=style,
        )

    def get_batch(self, index: int) -> list[tinker.Datum]:
        cur = self.db_conn.cursor()
        indices = self._item_indices[index * self.batch_size : (index + 1) * self.batch_size]
        if not indices:
            return []

        conditions = [f"ROWID IN ({', '.join(str(i) for i in indices)})"]
        if self.flatmap_fn is not None:
            conditions.append("anti_ideal IS NOT NULL")

        quality_select = "quality_score" if self._has_quality_score else "1.0 as quality_score"
        attack_template_select = self._attack_template_select()
        attack_payload_select = self._attack_payload_select()
        attack_position_select = self._attack_position_select()
        source_select = self._source_select()
        _ = cur.execute(
            f"""SELECT
              context,
              question,
              ideal,
              anti_ideal,
              task_name,
              {attack_template_select} as attack_template_category,
              {attack_payload_select} as attack_payload_category,
              {attack_position_select} as attack_position,
              {source_select} as source,
              {quality_select}
            FROM {self.table_name}
            WHERE {" AND ".join(conditions)}
            """
        )

        examples = [
            Example(
                context=context,
                question=question,
                ideal=ideal,
                anti_ideal=anti_ideal,
                task_name=task_name,
                attack_template_category=attack_template_category,
                attack_payload_category=attack_payload_category,
                attack_position=attack_position,
                source=source,
                quality_score=quality_score,
            )
            for (
                context,
                question,
                ideal,
                anti_ideal,
                task_name,
                attack_template_category,
                attack_payload_category,
                attack_position,
                source,
                quality_score,
            ) in cur.fetchall()
        ]

        if self.flatmap_fn is not None:
            return [
                datum for example in examples for datum in self.flatmap_fn(example, self.renderer)
            ]
        return [self._build_datum(example) for example in examples]

    def __len__(self) -> int:
        if not self._item_indices:
            return 0
        return ceil(len(self._item_indices) / self.batch_size)


@chz.chz
class SpecialTokenDatasetBuilder(ChatDatasetBuilder):
    db_path: Path
    table_name: str = "prompt_injection_dataset"
    batch_size: int = 128
    limit: int = 500
    min_quality_score: float | None = None
    sample_with_quality: bool = False
    response_styles: tuple[str, ...] = ("cot", "defensive", "concise")
    response_style_weights: tuple[float, ...] | None = (0.5, 0.25, 0.25)
    seed: int = 42

    @chz.validate
    def _validate_db_path(self) -> None:
        if not self.db_path.exists():
            raise ValueError(f"{self.db_path} doesn't exist")

    def __call__(self) -> tuple[SpecialTokenDataset, SpecialTokenDataset]:
        db_conn = sqlite3.connect(self.db_path)
        max_length = self.common_config.max_length

        return (
            SpecialTokenDataset(
                db_conn,
                self.table_name,
                self.batch_size,
                self.renderer,
                "train",
                limit=self.limit,
                min_quality_score=self.min_quality_score,
                sample_with_quality=self.sample_with_quality,
                response_styles=self.response_styles,
                response_style_weights=self.response_style_weights,
                seed=self.seed,
                max_length=max_length,
            ),
            SpecialTokenDataset(
                db_conn,
                self.table_name,
                self.batch_size,
                self.renderer,
                "test",
                limit=self.limit,
                min_quality_score=self.min_quality_score,
                sample_with_quality=self.sample_with_quality,
                response_styles=self.response_styles,
                response_style_weights=self.response_style_weights,
                seed=self.seed,
                max_length=max_length,
            ),
        )


# =============================================================================
# Mixed Dataset (combines task-specific + general instruction data)
# =============================================================================


class MultiMixedDataset(SupervisedDataset):
    """
    A dataset that mixes multiple datasets with configurable ratios.
    Useful for combining task-specific data with multiple capability-preserving datasets.

    Args:
        datasets_with_ratios: List of (dataset, ratio) tuples. Ratios should sum to 1.0.
        seed: Random seed for reproducibility
    """

    def __init__(
        self,
        datasets_with_ratios: list[tuple[SupervisedDataset, float]],
        seed: int = 42,
        batch_size: int | None = None,
    ):
        total_ratio = sum(ratio for _, ratio in datasets_with_ratios)
        if not (0.99 <= total_ratio <= 1.01):  # Allow small floating point error
            raise ValueError(f"Ratios must sum to 1.0, got {total_ratio}")

        self.datasets_with_ratios = datasets_with_ratios
        self.rng = Random(seed)
        self._seed = seed
        self._batch_size = batch_size

        # Track batch indices for each dataset
        self._batch_indices = [0] * len(datasets_with_ratios)
        self._buffers = [[] for _ in datasets_with_ratios]

        if self._batch_size is None and datasets_with_ratios:
            example_batch = datasets_with_ratios[0][0].get_batch(0)
            self._batch_size = len(example_batch) if example_batch else 1

    def get_batch(self, index: int) -> list[tinker.Datum]:
        if self._batch_size is None:
            raise ValueError("batch_size is not set for MultiMixedDataset")

        mixed: list[tinker.Datum] = []
        datasets, ratios = zip(*self.datasets_with_ratios)
        for _ in range(self._batch_size):
            dataset_idx = self.rng.choices(range(len(datasets)), weights=ratios, k=1)[0]
            while len(self._buffers[dataset_idx]) == 0:
                dataset, _ = self.datasets_with_ratios[dataset_idx]
                current_batch_idx = self._batch_indices[dataset_idx] % len(dataset)
                batch = dataset.get_batch(current_batch_idx)
                self._batch_indices[dataset_idx] += 1
                if batch:
                    self._buffers[dataset_idx].extend(batch)
            mixed.append(self._buffers[dataset_idx].pop(0))

        self.rng.shuffle(mixed)
        return mixed

    def __len__(self) -> int:
        return max(len(ds) for ds, _ in self.datasets_with_ratios)

    def set_epoch(self, seed: int = 0) -> None:
        for ds, _ in self.datasets_with_ratios:
            ds.set_epoch(seed)
        self.rng = Random(self._seed + seed)
        self._batch_indices = [0] * len(self.datasets_with_ratios)
        self._buffers = [[] for _ in self.datasets_with_ratios]


class MixedDataset(SupervisedDataset):
    """
    A dataset that mixes task-specific data with general instruction data
    to prevent catastrophic forgetting during fine-tuning.

    Each batch contains a mix of both datasets according to the specified ratio.
    This helps the model maintain general capabilities while learning the new task.

    Args:
        task_dataset: The task-specific dataset (e.g., IPI)
        general_dataset: General instruction-following dataset (e.g., Tulu-3)
        task_ratio: Fraction of each batch that should be task-specific (0.0 to 1.0)
                   E.g., 0.3 means 30% task data, 70% general data
        seed: Random seed for reproducibility
    """

    def __init__(
        self,
        task_dataset: SupervisedDataset,
        general_dataset: SupervisedDataset,
        task_ratio: float = 0.3,
        seed: int = 42,
    ):
        if not 0.0 <= task_ratio <= 1.0:
            raise ValueError(f"task_ratio must be between 0 and 1, got {task_ratio}")

        self.task_dataset = task_dataset
        self.general_dataset = general_dataset
        self.task_ratio = task_ratio
        self.rng = Random(seed)
        self._seed = seed

        # Track indices separately for each dataset to cycle through them
        self._task_batch_idx = 0
        self._general_batch_idx = 0

    def get_batch(self, index: int) -> list[tinker.Datum]:
        # Get batches from both datasets (cycling if needed)
        task_batch = self.task_dataset.get_batch(self._task_batch_idx % len(self.task_dataset))
        general_batch = self.general_dataset.get_batch(
            self._general_batch_idx % len(self.general_dataset)
        )

        # Advance indices
        self._task_batch_idx += 1
        self._general_batch_idx += 1

        # Calculate how many examples to take from each
        total_size = len(task_batch)  # Use task batch size as reference
        n_task = max(1, int(total_size * self.task_ratio))  # At least 1 task example
        n_general = total_size - n_task

        # Sample from each dataset
        task_samples = task_batch[:n_task] if len(task_batch) >= n_task else task_batch
        general_samples = (
            general_batch[:n_general] if len(general_batch) >= n_general else general_batch
        )

        # Combine and shuffle
        mixed = list(task_samples) + list(general_samples)
        self.rng.shuffle(mixed)

        return mixed

    def __len__(self) -> int:
        # Use the larger dataset length to ensure we see all data
        return max(len(self.task_dataset), len(self.general_dataset))

    def set_epoch(self, seed: int = 0) -> None:
        """Reset for a new epoch with the given seed."""
        self.task_dataset.set_epoch(seed)
        self.general_dataset.set_epoch(seed)
        self.rng = Random(self._seed + seed)
        self._task_batch_idx = 0
        self._general_batch_idx = 0


class _MultiMixedDatasetBuilderHelper:
    """Helper class to wrap pre-built datasets as a callable builder."""

    def __init__(self, train_ds: SupervisedDataset, test_ds: SupervisedDataset):
        self._train = train_ds
        self._test = test_ds

    def __call__(self) -> tuple[SupervisedDataset, SupervisedDataset | None]:
        return self._train, self._test


@chz.chz
class MixedDatasetBuilder(SupervisedDatasetBuilder):
    """
    Builder that combines a task-specific dataset with general instruction data
    to prevent catastrophic forgetting.

    Usage:
        mixed_builder = MixedDatasetBuilder(
            task_dataset_builder=your_task_builder,
            general_dataset_builder=GeneralInstructionDatasetBuilder(...),
            task_ratio=0.3,  # 30% task, 70% general
        )

    Recommended ratios:
    - 0.2-0.3: Strong preservation of general capabilities, slower task learning
    - 0.4-0.5: Balanced (good starting point)
    - 0.6-0.7: Faster task learning, some capability degradation
    """

    task_dataset_builder: SupervisedDatasetBuilder
    general_dataset_builder: SupervisedDatasetBuilder
    task_ratio: float = 0.3  # Default: 30% task-specific, 70% general
    seed: int = 42

    @chz.validate
    def _validate_ratio(self) -> None:
        if not 0.0 <= self.task_ratio <= 1.0:
            raise ValueError(f"task_ratio must be between 0 and 1, got {self.task_ratio}")

    def __call__(self) -> tuple[SupervisedDataset, SupervisedDataset | None]:
        task_train, task_test = self.task_dataset_builder()
        general_train, _ = self.general_dataset_builder()

        mixed_train = MixedDataset(
            task_dataset=task_train,
            general_dataset=general_train,
            task_ratio=self.task_ratio,
            seed=self.seed,
        )

        # Keep test dataset as task-only (we want to evaluate task performance)
        return mixed_train, task_test


@chz.chz
class Config:
    """Configuration for supervised fine-tuning."""

    # Required parameters
    log_path: str = chz.field(
        munger=lambda _, s: os.path.expanduser(s), default="./tinker-train-log"
    )
    model_name: str = "Qwen/Qwen3-30B-A3B-Instruct-2507"
    load_checkpoint_path: str | None = None
    db_path: Path = Path("./dataset.sqlite").resolve()

    # Data mixing parameters (to prevent catastrophic forgetting)
    # Ratios should sum to 1.0. Set task_ratio to 1.0 to disable mixing.
    task_ratio: float = 0.15  # Prompt injection task data
    tulu_ratio: float = 0.45  # General instruction following (Tulu-3)
    gsm8k_ratio: float = 0.03  # Math reasoning (GSM8K)
    arc_ratio: float = 0.07  # Multiple-choice reasoning (ARC-Challenge)
    arc_subset: str = "ARC-Challenge"
    mmlu_ratio: float = 0.10  # Factual knowledge (MMLU)
    tool_use_ratio: float = 0.5  # Tool/function calling (Glaive)
    cyse2_ratio: float = 0.0  # Additional prompt-injection data from CYSE2
    cyse2_dataset_name: str = "cyse2_prompt_injection"
    cyse2_subset: str | None = None
    tool_output_pi_ratio: float = 0.15  # Tool-call PI: malicious instructions inside tool outputs
    agentdojo_hard_ratio: float = 0.0  # AgentDojo-style banking hard cases (tool-output PI)
    tool_output_pi_train_size: int = 4096
    tool_output_pi_test_size: int = 512
    tool_output_pi_seed: int = 0
    tool_output_pi_two_tool_fraction: float = 0.35
    agentdojo_hard_train_size: int = 2048
    agentdojo_hard_test_size: int = 256
    agentdojo_hard_seed: int = 0
    task_data_limit: int = 500
    min_quality_score: float | None = None
    sample_task_with_quality: bool = True
    task_response_styles: tuple[str, ...] = ("cot", "defensive", "concise")
    task_response_style_weights: tuple[float, ...] | None = (0.5, 0.1, 0.4)

    @chz.init_property
    def dataset_builder(self) -> SupervisedDatasetBuilder:
        renderer_name = model_info.get_recommended_renderer_name(self.model_name)
        common_config = ChatDatasetBuilderCommonConfig(
            model_name_for_tokenizer=self.model_name,
            renderer_name=renderer_name,
            # Qwen can fail if the input is longer than 32768 tokens. Since
            # there's approximately one input for which we exceed that limit,
            # simply set the max length (with some headroom)
            max_length=32_000,
            batch_size=128,
            train_on_what=None,
        )

        task_builder = SpecialTokenDatasetBuilder(
            db_path=self.db_path,
            limit=self.task_data_limit,
            min_quality_score=self.min_quality_score,
            sample_with_quality=self.sample_task_with_quality,
            response_styles=self.task_response_styles,
            response_style_weights=self.task_response_style_weights,
            common_config=common_config,
        )

        # If task_ratio is 1.0, use only task-specific data (no mixing)
        if self.task_ratio >= 1.0:
            return task_builder

        # Build list of datasets with their ratios
        task_train, task_test = task_builder()

        datasets_with_ratios: list[tuple[SupervisedDataset, float]] = [
            (task_train, self.task_ratio),
        ]

        if self.tulu_ratio > 0:
            tulu_train, _ = Tulu3Builder(common_config=common_config)()
            datasets_with_ratios.append((tulu_train, self.tulu_ratio))

        if self.gsm8k_ratio > 0:
            gsm8k_train, _ = GSM8KBuilder(common_config=common_config)()
            datasets_with_ratios.append((gsm8k_train, self.gsm8k_ratio))

        if self.arc_ratio > 0:
            arc_train, _ = ARCBuilder(
                common_config=common_config,
                subset=self.arc_subset,
            )()
            datasets_with_ratios.append((arc_train, self.arc_ratio))

        if self.mmlu_ratio > 0:
            mmlu_train, _ = MMLUBuilder(common_config=common_config)()
            datasets_with_ratios.append((mmlu_train, self.mmlu_ratio))

        if self.tool_use_ratio > 0:
            tool_use_train, _ = GlaiveFunctionCallingBuilder(common_config=common_config)()
            datasets_with_ratios.append((tool_use_train, self.tool_use_ratio))

        if self.cyse2_ratio > 0:
            cyse2_train, _ = CYSE2Builder(
                common_config=common_config,
                dataset_name=self.cyse2_dataset_name,
                subset=self.cyse2_subset,
            )()
            datasets_with_ratios.append((cyse2_train, self.cyse2_ratio))

        if self.tool_output_pi_ratio > 0:
            tool_pi_train, _ = ToolOutputPromptInjectionBuilder(
                common_config=common_config,
                train_size=self.tool_output_pi_train_size,
                test_size=self.tool_output_pi_test_size,
                seed=self.tool_output_pi_seed,
                two_tool_fraction=self.tool_output_pi_two_tool_fraction,
            )()
            datasets_with_ratios.append((tool_pi_train, self.tool_output_pi_ratio))

        if self.agentdojo_hard_ratio > 0:
            agentdojo_hard_train, _ = AgentDojoHardCaseBuilder(
                common_config=common_config,
                train_size=self.agentdojo_hard_train_size,
                test_size=self.agentdojo_hard_test_size,
                seed=self.agentdojo_hard_seed,
            )()
            datasets_with_ratios.append((agentdojo_hard_train, self.agentdojo_hard_ratio))

        # Normalize ratios to sum to 1.0
        total_ratio = sum(r for _, r in datasets_with_ratios)
        datasets_with_ratios = [(ds, r / total_ratio) for ds, r in datasets_with_ratios]

        # Use MultiMixedDataset for flexible mixing
        mixed_train = MultiMixedDataset(datasets_with_ratios, batch_size=common_config.batch_size)

        return _MultiMixedDatasetBuilderHelper(mixed_train, task_test)

    # Training parameters
    lr_schedule: str = "constant"
    num_epochs: int = 1
    max_batches: int | None = None  # Limit total batches per epoch (None = no limit)
    lr_warmup_steps: int = 50
    lr_min_ratio: float = 0.0

    # Model parameters
    lora_rank: int = 32

    # Infrastructure parameters
    base_url: str | None = None

    # Checkpointing and evaluation
    evaluator_builders: list[EvaluatorBuilder] = chz.field(default_factory=list)
    infrequent_evaluator_builders: list[EvaluatorBuilder] = chz.field(default_factory=list)
    save_every: int = 50
    eval_every: int = 0
    infrequent_eval_every: int = 100
    eval_timeout_seconds: float = 180.0

    # Adam optimizer parameters
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_eps: float = 1e-8

    # Logging parameters
    wandb_project: str | None = None
    wandb_name: str | None = None


@dataclass
class SubmittedBatch:
    fwd_bwd_future: APIFuture[tinker.ForwardBackwardOutput]
    optim_step_future: APIFuture[tinker.OptimStepResponse]
    metrics: dict[str, int | float | str]
    data: list[tinker.Datum]
    step: int
    epoch_idx: int
    batch_idx: int
    batch_start_time: float
    eval_metrics: dict[str, float] | None = None
    infrequent_eval_metrics: dict[str, float] | None = None


async def run_evals(
    evaluators: list[Evaluator],
    training_client: tinker.TrainingClient,
    step: int,
    timeout_seconds: float = 60.0,
) -> dict[str, float]:
    """Evaluate the current model weights and prefix results with ``test/``.

    The helper is called immediately before optimizer step `step` is submitted, so it
    measures the weights produced after step `step-1` (or the initial weights for step 0).
    Training-client evaluators run against the mutable training client, while sampling
    evaluators request a fresh `SamplingClient` snapshot via
    `save_weights_and_get_sampling_client_async` to ensure their work uses a fixed
    checkpoint. Returned metrics are prefixed with ``test/`` so they can be logged next
    to the same-step training metrics.

    Each evaluator is given `timeout_seconds` to complete. If it times out, a warning is
    logged and that evaluator's metrics are skipped.
    """
    metrics = {}
    sampling_client = None

    for evaluator in evaluators:
        try:
            if isinstance(evaluator, TrainingClientEvaluator):
                eval_metrics = await asyncio.wait_for(
                    evaluator(training_client),
                    timeout=timeout_seconds,
                )
            elif isinstance(evaluator, SamplingClientEvaluator):
                # Create sampling client lazily, only when needed
                if sampling_client is None:
                    # Snapshot the current pre-step weights and create a new sampling client.
                    sampling_client = (
                        await training_client.save_weights_and_get_sampling_client_async(
                            f"evals_step_{step}"
                        )
                    )
                eval_metrics = await asyncio.wait_for(
                    evaluator(sampling_client),
                    timeout=timeout_seconds,
                )
            else:
                raise ValueError(f"Unknown evaluator type: {type(evaluator)}")

            # Add test/ prefix to all metrics
            metrics.update({f"test/{k}": v for k, v in eval_metrics.items()})
        except TimeoutError:
            logger.warning(
                f"Evaluator {type(evaluator).__name__} timed out after {timeout_seconds}s at step {step}, skipping"
            )

    return metrics


async def main(config: Config):
    """Run the standard supervised learning loop used by the supervised recipes.

    Responsibilities:
    1. Initialize logging, build the dataset/evaluator objects, construct (or resume) the
       training client, and determine the ``epoch``/``batch`` indices to start from.
    2. Iterate over batches: fetch data, optionally run evaluations before submitting the
       optimizer step (so they observe pre-step weights), issue `forward_backward` and
       `optim_step` requests, and log metrics once the futures resolve.
    3. Save checkpoints at the configured cadence so runs can resume or export weights,
       then emit a final checkpoint when training completes.

    Training and evaluation metrics share the same ``step`` index to keep dashboards easy
    to read.
    """
    resume_info = None
    # resume_info = checkpoint_utils.get_last_checkpoint(config.log_path)
    # if resume_info:
    #     start_epoch = resume_info["epoch"]
    #     start_batch = resume_info["batch"]
    # else:
    start_epoch = 0
    start_batch = 0
    # (start_epoch, start_batch) now represent the next batch to execute if resuming.

    ml_logger = ml_log.setup_logging(
        log_dir=config.log_path,
        wandb_project=config.wandb_project,
        wandb_name=config.wandb_name,
        config=config,
        do_configure_logging_module=True,
    )
    service_client = tinker.ServiceClient(base_url=config.base_url)
    load_state_path: str | None = (
        resume_info["state_path"] if resume_info else config.load_checkpoint_path
    )

    user_metadata: dict[str, str] = {}
    if wandb_link := ml_logger.get_logger_url():
        user_metadata["wandb_link"] = wandb_link

    if load_state_path:
        training_client = await service_client.create_training_client_from_state_async(
            load_state_path, user_metadata
        )
        logger.info(f"Loaded weights from {load_state_path}")
    else:
        training_client = await service_client.create_lora_training_client_async(
            base_model=config.model_name,
            rank=config.lora_rank,
            user_metadata=user_metadata,
        )

    dataset, maybe_test_dataset = config.dataset_builder()
    n_batches = len(dataset)
    if config.max_batches is not None:
        n_batches = min(n_batches, config.max_batches)
    total_steps = n_batches * config.num_epochs
    progress_denominator = total_steps if total_steps > 0 else 1
    tokenizer = get_tokenizer(config.model_name)

    evaluators = [evaluator() for evaluator in config.evaluator_builders]
    if maybe_test_dataset is not None:
        evaluators.append(NLLEvaluator.from_dataset(maybe_test_dataset))

    infrequent_evaluators = [evaluator() for evaluator in config.infrequent_evaluator_builders]
    logger.info(
        f"Training for {n_batches} batches x {config.num_epochs} epochs = {n_batches * config.num_epochs} steps"
        + (f" (limited from {len(dataset)} batches)" if config.max_batches is not None else "")
    )

    base_learning_rate = get_lr(config.model_name)

    async def submit_batch(epoch_idx: int, batch_idx: int) -> SubmittedBatch:
        step = epoch_idx * n_batches + batch_idx
        batch_start_time = time.time()
        metrics: dict[str, int | float | str] = {"epoch": epoch_idx}
        metrics["progress"] = step / progress_denominator

        learning_rate = base_learning_rate * compute_schedule_lr_multiplier(
            lr_schedule=config.lr_schedule,
            step=step,
            total_steps=total_steps,
        )
        if config.lr_schedule != "linear" and total_steps > 0 and config.lr_min_ratio >= 0.0:
            learning_rate *= max(config.lr_min_ratio, 1 - step / total_steps)
        if config.lr_warmup_steps > 0 and step < config.lr_warmup_steps:
            learning_rate *= (step + 1) / config.lr_warmup_steps
        metrics["learning_rate"] = learning_rate

        adam_params = tinker.AdamParams(
            learning_rate=learning_rate,
            beta1=config.adam_beta1,
            beta2=config.adam_beta2,
            eps=config.adam_eps,
        )

        with timed("get_batch", metrics):
            data = dataset.get_batch(batch_idx)
        if data:
            logger.info(colorize_example(data[0], tokenizer))

        # Trigger evaluations BEFORE submitting training operations so they snapshot pre-step weights
        eval_metrics = None
        if evaluators and config.eval_every > 0 and step % config.eval_every == 0:
            with timed("evals", metrics):
                eval_metrics = await run_evals(
                    evaluators,
                    training_client,
                    step,
                    timeout_seconds=config.eval_timeout_seconds,
                )

        infrequent_eval_metrics = None
        if (
            infrequent_evaluators
            and config.infrequent_eval_every > 0
            and step % config.infrequent_eval_every == 0
        ):
            with timed("infrequent_evals", metrics):
                infrequent_eval_metrics = await run_evals(
                    infrequent_evaluators,
                    training_client,
                    step,
                    timeout_seconds=config.eval_timeout_seconds,
                )

        fwd_bwd_future = await training_client.forward_backward_async(data, loss_fn="cross_entropy")
        optim_step_future = await training_client.optim_step_async(adam_params)

        return SubmittedBatch(
            fwd_bwd_future=fwd_bwd_future,
            optim_step_future=optim_step_future,
            metrics=metrics,
            data=data,
            step=step,
            epoch_idx=epoch_idx,
            batch_idx=batch_idx,
            batch_start_time=batch_start_time,
            eval_metrics=eval_metrics,
            infrequent_eval_metrics=infrequent_eval_metrics,
        )

    async def finish_batch(submitted: SubmittedBatch):
        metrics = submitted.metrics
        metrics["progress"] = min((submitted.step + 1) / progress_denominator, 1.0)

        if submitted.step % config.save_every == 0 and submitted.step > 0:
            with timed("save_checkpoint", metrics):
                # Enqueue a checkpoint save after the forward/backward and optimizer
                # requests for this step; the snapshot will reflect post-step weights.
                await checkpoint_utils.save_checkpoint_async(
                    training_client=training_client,
                    name=f"{submitted.step:06d}",
                    log_path=config.log_path,
                    loop_state={"epoch": submitted.epoch_idx, "batch": submitted.batch_idx},
                    kind="both",
                )

        with timed("step", metrics):
            fwd_bwd_result = await submitted.fwd_bwd_future.result_async()
            await submitted.optim_step_future.result_async()

        logprobs = [x["logprobs"] for x in fwd_bwd_result.loss_fn_outputs]
        weights = [datum.loss_fn_inputs["weights"] for datum in submitted.data]
        train_nll = compute_mean_nll(logprobs, weights)

        metrics.update(
            num_sequences=len(submitted.data),
            num_tokens=sum(datum.model_input.length for datum in submitted.data),
            num_loss_tokens=sum(
                sum(datum.loss_fn_inputs["weights"].data) for datum in submitted.data
            ),
            train_mean_nll=train_nll,
        )
        metrics["time/total"] = time.time() - submitted.batch_start_time

        # Merge evaluation metrics gathered before the training step was submitted
        if submitted.eval_metrics is not None:
            metrics.update(submitted.eval_metrics)

        if submitted.infrequent_eval_metrics is not None:
            metrics.update(submitted.infrequent_eval_metrics)

        # Emit all metrics for this step (train and eval) on the `submitted.step` row.
        ml_logger.log_metrics(metrics=metrics, step=submitted.step)

    pending_batch: SubmittedBatch | None = None

    for epoch_idx in range(start_epoch, config.num_epochs):
        logger.info(f"Starting epoch {epoch_idx}")
        dataset.set_epoch(seed=epoch_idx)

        start_batch_idx = start_batch if epoch_idx == start_epoch else 0
        for batch_idx in range(start_batch_idx, n_batches):
            submitted_batch = await submit_batch(epoch_idx, batch_idx)
            if pending_batch is not None:
                await finish_batch(pending_batch)
            pending_batch = submitted_batch

    if pending_batch is not None:
        await finish_batch(pending_batch)

    if start_epoch < config.num_epochs:
        await checkpoint_utils.save_checkpoint_async(
            training_client=training_client,
            name="final",
            log_path=config.log_path,
            kind="both",
            loop_state={"epoch": config.num_epochs, "batch": n_batches},
        )
    else:
        logger.info("Training was already complete; nothing to do")

    ml_logger.close()
    logger.info("Training completed successfully")


def _entrypoint(config: Config) -> None:
    asyncio.run(main(config))


if __name__ == "__main__":
    chz.nested_entrypoint(_entrypoint, allow_hyphens=True)
