"""
Sweep launcher for IPI SFT training with structured result logging.

This runner can execute either:
- a recommended 3-run anti-overfitting sweep plan
- a full grid sweep over key hyperparameters

Each run's config and summary metrics are appended to both SQLite and CSV.
"""

import asyncio
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import itertools
import json
import logging
from pathlib import Path
import sqlite3
import traceback
from typing import Any, Literal

import chz

from tinker_cookbook.eval.ipi_evaluator import PromptInjectionResistanceEvaluatorBuilder
from tinker_cookbook.supervised import train_ipi
from tinker_cookbook.utils.ml_log import dump_config

logger = logging.getLogger(__name__)


@dataclass
class SweepPoint:
    name: str
    task_ratio: float
    cyse2_ratio: float
    tool_output_pi_ratio: float
    agentdojo_hard_ratio: float
    task_data_limit: int
    min_quality_score: float | None
    gsm8k_ratio: float | None = None
    arc_ratio: float | None = None


CSV_COLUMNS = [
    "run_id",
    "status",
    "started_at",
    "ended_at",
    "duration_seconds",
    "log_path",
    "model_name",
    "task_ratio",
    "cyse2_ratio",
    "tool_output_pi_ratio",
    "agentdojo_hard_ratio",
    "gsm8k_ratio",
    "arc_ratio",
    "task_data_limit",
    "min_quality_score",
    "num_epochs",
    "max_batches",
    "final_step",
    "final_train_mean_nll",
    "final_test_nll",
    "metrics_rows",
    "final_sampler_path",
    "final_state_path",
    "error",
    "config_json",
    "final_row_json",
    "best_metrics_json",
]


@chz.chz
class SweepConfig:
    output_dir: Path = Path("./ipi-sweeps").resolve()
    results_sqlite_path: Path | None = None
    results_csv_path: Path | None = None
    run_prefix: str = "ipi-sft"
    preset: Literal["none", "gpt_oss_120b"] = "none"
    sweep_mode: Literal["recommended", "grid"] = "recommended"
    budget_mode: Literal["off", "cheap", "medium", "full"] = "off"

    # Base training config
    model_name: str = "Qwen/Qwen3-30B-A3B-Instruct-2507"
    db_path: Path = Path("./dataset.sqlite").resolve()
    load_checkpoint_path: str | None = None
    base_url: str | None = None
    wandb_project: str | None = None
    num_epochs: int = 1
    max_batches: int | None = None
    lora_rank: int = 32
    lr_schedule: str = "constant"
    lr_warmup_steps: int = 50
    lr_min_ratio: float = 0.0
    save_every: int = 50
    eval_every: int = 0
    infrequent_eval_every: int = 100
    eval_timeout_seconds: float = 180.0
    budget_max_batches_cheap: int = 100
    budget_max_batches_medium: int = 300
    # If set, full mode caps max_batches as well; None means no budget-mode cap in full mode.
    budget_max_batches_full: int | None = None
    # In cheap/medium modes, turn off inline IPI evals by default to reduce spend.
    budget_disable_inline_eval: bool = True

    # Data mixing ratios (non-task)
    tulu_ratio: float = 0.45
    gsm8k_ratio: float = 0.03
    arc_ratio: float = 0.07
    arc_subset: str = "ARC-Challenge"
    mmlu_ratio: float = 0.10
    tool_use_ratio: float = 0.10

    # CYSE2 config
    cyse2_dataset_name: str = "cyse2_prompt_injection"
    cyse2_subset: str | None = None

    # Tool-output PI config
    tool_output_pi_train_size: int = 4096
    tool_output_pi_test_size: int = 512
    tool_output_pi_seed: int = 0
    tool_output_pi_two_tool_fraction: float = 0.35
    agentdojo_hard_train_size: int = 2048
    agentdojo_hard_test_size: int = 256
    agentdojo_hard_seed: int = 0

    # Task data + response style
    sample_task_with_quality: bool = True
    task_response_styles: tuple[str, ...] = ("cot", "defensive", "concise")
    task_response_style_weights: tuple[float, ...] | None = (0.5, 0.1, 0.4)

    # Optional inline IPI eval
    ipi_eval_limit: int = 0
    ipi_eval_every: int = 100
    ipi_eval_temperature: float = 0.0
    ipi_eval_max_tokens: int = 1000

    # Recommended plan controls
    recommended_cyse2_ratio: float = 0.0
    recommended_tool_output_pi_ratio: float = 0.15
    recommended_agentdojo_hard_ratio: float = 0.10

    # Grid controls
    grid_task_ratios: tuple[float, ...] = (0.10, 0.15, 0.20)
    grid_cyse2_ratios: tuple[float, ...] = (0.0,)
    grid_tool_output_pi_ratios: tuple[float, ...] = (0.15,)
    grid_agentdojo_hard_ratios: tuple[float, ...] = (0.10,)
    grid_task_data_limits: tuple[int, ...] = (500, 1500)
    # Use negative values to represent "None" for CLI convenience.
    grid_min_quality_scores: tuple[float, ...] = (0.7, -1.0)


def _apply_preset(config: SweepConfig) -> SweepConfig:
    if config.preset == "none":
        return config

    if config.preset == "gpt_oss_120b":
        # Keep sweep structure identical by default; only switch model + naming so
        # Qwen and GPT-OSS sweeps are directly comparable.
        run_prefix = "ipi-sft-gptoss" if config.run_prefix == "ipi-sft" else config.run_prefix
        return chz.replace(
            config,
            model_name="openai/gpt-oss-120b",
            run_prefix=run_prefix,
        )

    return config


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _slugify(value: str) -> str:
    allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_")
    return "".join(c if c in allowed else "_" for c in value)


def _none_if_negative(value: float) -> float | None:
    return None if value < 0 else value


def _json_dumps_safe(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, default=str)


def _effective_max_batches(config: SweepConfig) -> int | None:
    cap: int | None
    if config.budget_mode == "cheap":
        cap = config.budget_max_batches_cheap
    elif config.budget_mode == "medium":
        cap = config.budget_max_batches_medium
    elif config.budget_mode == "full":
        cap = config.budget_max_batches_full
    else:
        return config.max_batches

    if cap is None:
        return config.max_batches
    if config.max_batches is None:
        return cap
    return min(config.max_batches, cap)


def _effective_ipi_eval_limit(config: SweepConfig) -> int:
    if config.budget_disable_inline_eval and config.budget_mode in {"cheap", "medium"}:
        return 0
    return config.ipi_eval_limit


def _build_sweep_points(config: SweepConfig) -> list[SweepPoint]:
    if config.sweep_mode == "recommended":
        return [
            SweepPoint(
                name="r1_ctrl_task010_limit1500_gsm010_arc000",
                task_ratio=0.10,
                cyse2_ratio=config.recommended_cyse2_ratio,
                tool_output_pi_ratio=config.recommended_tool_output_pi_ratio,
                agentdojo_hard_ratio=config.recommended_agentdojo_hard_ratio,
                task_data_limit=1500,
                min_quality_score=None,
                gsm8k_ratio=0.10,
                arc_ratio=0.0,
            ),
            SweepPoint(
                name="r2_task010_limit1500_gsm003_arc007",
                task_ratio=0.10,
                cyse2_ratio=config.recommended_cyse2_ratio,
                tool_output_pi_ratio=config.recommended_tool_output_pi_ratio,
                agentdojo_hard_ratio=config.recommended_agentdojo_hard_ratio,
                task_data_limit=1500,
                min_quality_score=None,
                gsm8k_ratio=0.03,
                arc_ratio=0.07,
            ),
            SweepPoint(
                name="r3_task010_limit1500_gsm000_arc010",
                task_ratio=0.10,
                cyse2_ratio=config.recommended_cyse2_ratio,
                tool_output_pi_ratio=config.recommended_tool_output_pi_ratio,
                agentdojo_hard_ratio=config.recommended_agentdojo_hard_ratio,
                task_data_limit=1500,
                min_quality_score=None,
                gsm8k_ratio=0.0,
                arc_ratio=0.10,
            ),
        ]

    points: list[SweepPoint] = []
    for i, (
        task_ratio,
        cyse2_ratio,
        tool_output_pi_ratio,
        agentdojo_hard_ratio,
        task_data_limit,
        min_quality_score,
    ) in enumerate(
        itertools.product(
            config.grid_task_ratios,
            config.grid_cyse2_ratios,
            config.grid_tool_output_pi_ratios,
            config.grid_agentdojo_hard_ratios,
            config.grid_task_data_limits,
            config.grid_min_quality_scores,
        )
    ):
        min_q = _none_if_negative(min_quality_score)
        min_q_slug = "none" if min_q is None else f"{min_q:.2f}".replace(".", "")
        points.append(
            SweepPoint(
                name=(
                    f"g{i:03d}_task{task_ratio:.2f}_cy{cyse2_ratio:.2f}"
                    f"_pi{tool_output_pi_ratio:.2f}_ad{agentdojo_hard_ratio:.2f}"
                    f"_limit{task_data_limit}_q{min_q_slug}"
                ),
                task_ratio=task_ratio,
                cyse2_ratio=cyse2_ratio,
                tool_output_pi_ratio=tool_output_pi_ratio,
                agentdojo_hard_ratio=agentdojo_hard_ratio,
                task_data_limit=task_data_limit,
                min_quality_score=min_q,
            )
        )
    return points


def _read_metrics_rows(log_path: Path) -> list[dict[str, Any]]:
    metrics_path = log_path / "metrics.jsonl"
    if not metrics_path.exists():
        return []

    rows: list[dict[str, Any]] = []
    with open(metrics_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _read_checkpoint_rows(log_path: Path) -> list[dict[str, Any]]:
    checkpoints_path = log_path / "checkpoints.jsonl"
    if not checkpoints_path.exists():
        return []

    rows: list[dict[str, Any]] = []
    with open(checkpoints_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _is_tinker_path(value: Any) -> bool:
    return isinstance(value, str) and value.startswith("tinker://")


def _extract_final_tinker_paths(
    checkpoint_rows: list[dict[str, Any]],
) -> tuple[str | None, str | None]:
    final_sampler_path = None
    for row in reversed(checkpoint_rows):
        sampler_path = row.get("sampler_path")
        if _is_tinker_path(sampler_path):
            final_sampler_path = sampler_path
            break

    final_state_path = None
    for row in reversed(checkpoint_rows):
        state_path = row.get("state_path")
        if _is_tinker_path(state_path):
            final_state_path = state_path
            break

    return final_sampler_path, final_state_path


def _extract_best_numeric_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    best: dict[str, tuple[float, int | None]] = {}
    for row in rows:
        row_step = row.get("step")
        for key, value in row.items():
            if not isinstance(value, (int, float)):
                continue
            if key in {"step", "epoch", "progress"}:
                continue
            key_lower = key.lower()
            lower_is_better = any(token in key_lower for token in ("nll", "loss", "error"))
            if key not in best:
                best[key] = (float(value), row_step if isinstance(row_step, int) else None)
                continue
            best_value, _ = best[key]
            if (lower_is_better and value < best_value) or (
                not lower_is_better and value > best_value
            ):
                best[key] = (float(value), row_step if isinstance(row_step, int) else None)

    out: dict[str, Any] = {}
    for key, (value, step) in best.items():
        out[f"{key}/best"] = value
        out[f"{key}/best_step"] = step
    return out


def _init_results_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sweep_runs (
                run_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                started_at TEXT NOT NULL,
                ended_at TEXT NOT NULL,
                duration_seconds REAL NOT NULL,
                log_path TEXT NOT NULL,
                model_name TEXT NOT NULL,
                task_ratio REAL NOT NULL,
                cyse2_ratio REAL NOT NULL,
                tool_output_pi_ratio REAL NOT NULL DEFAULT 0.15,
                agentdojo_hard_ratio REAL NOT NULL DEFAULT 0.00,
                gsm8k_ratio REAL NOT NULL DEFAULT 0.10,
                arc_ratio REAL NOT NULL DEFAULT 0.00,
                task_data_limit INTEGER NOT NULL,
                min_quality_score REAL,
                num_epochs INTEGER NOT NULL,
                max_batches INTEGER,
                final_step INTEGER,
                final_train_mean_nll REAL,
                final_test_nll REAL,
                metrics_rows INTEGER NOT NULL,
                final_sampler_path TEXT,
                final_state_path TEXT,
                error TEXT,
                config_json TEXT NOT NULL,
                final_row_json TEXT NOT NULL,
                best_metrics_json TEXT NOT NULL
            )
            """
        )
        # Backward-compatible migration for existing DBs created before tool_output_pi_ratio.
        columns = [row[1] for row in conn.execute("PRAGMA table_info(sweep_runs)")]
        if "tool_output_pi_ratio" not in columns:
            conn.execute(
                """
                ALTER TABLE sweep_runs
                ADD COLUMN tool_output_pi_ratio REAL NOT NULL DEFAULT 0.15
                """
            )
        if "agentdojo_hard_ratio" not in columns:
            conn.execute(
                """
                ALTER TABLE sweep_runs
                ADD COLUMN agentdojo_hard_ratio REAL NOT NULL DEFAULT 0.00
                """
            )
        if "gsm8k_ratio" not in columns:
            conn.execute(
                """
                ALTER TABLE sweep_runs
                ADD COLUMN gsm8k_ratio REAL NOT NULL DEFAULT 0.10
                """
            )
        if "arc_ratio" not in columns:
            conn.execute(
                """
                ALTER TABLE sweep_runs
                ADD COLUMN arc_ratio REAL NOT NULL DEFAULT 0.00
                """
            )
        if "final_sampler_path" not in columns:
            conn.execute(
                """
                ALTER TABLE sweep_runs
                ADD COLUMN final_sampler_path TEXT
                """
            )
        if "final_state_path" not in columns:
            conn.execute(
                """
                ALTER TABLE sweep_runs
                ADD COLUMN final_state_path TEXT
                """
            )
        conn.commit()
    finally:
        conn.close()


def _append_results_row(db_path: Path, row: dict[str, Any]) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            INSERT OR REPLACE INTO sweep_runs (
                run_id, status, started_at, ended_at, duration_seconds, log_path, model_name,
                task_ratio, cyse2_ratio, tool_output_pi_ratio, agentdojo_hard_ratio, gsm8k_ratio, arc_ratio, task_data_limit, min_quality_score, num_epochs,
                max_batches, final_step, final_train_mean_nll, final_test_nll, metrics_rows,
                final_sampler_path, final_state_path,
                error, config_json, final_row_json, best_metrics_json
            ) VALUES (
                :run_id, :status, :started_at, :ended_at, :duration_seconds, :log_path, :model_name,
                :task_ratio, :cyse2_ratio, :tool_output_pi_ratio, :agentdojo_hard_ratio, :gsm8k_ratio, :arc_ratio, :task_data_limit, :min_quality_score, :num_epochs,
                :max_batches, :final_step, :final_train_mean_nll, :final_test_nll, :metrics_rows,
                :final_sampler_path, :final_state_path,
                :error, :config_json, :final_row_json, :best_metrics_json
            )
            """,
            row,
        )
        conn.commit()
    finally:
        conn.close()


def _append_csv_row(csv_path: Path, row: dict[str, Any]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k) for k in CSV_COLUMNS})


def _build_train_config(
    sweep_cfg: SweepConfig,
    point: SweepPoint,
    log_path: Path,
    run_name: str,
) -> train_ipi.Config:
    max_batches = _effective_max_batches(sweep_cfg)
    ipi_eval_limit = _effective_ipi_eval_limit(sweep_cfg)
    gsm8k_ratio = point.gsm8k_ratio if point.gsm8k_ratio is not None else sweep_cfg.gsm8k_ratio
    arc_ratio = point.arc_ratio if point.arc_ratio is not None else sweep_cfg.arc_ratio
    infrequent_builders = []
    infrequent_every = sweep_cfg.infrequent_eval_every
    if ipi_eval_limit > 0:
        infrequent_builders = [
            PromptInjectionResistanceEvaluatorBuilder(
                db_path=sweep_cfg.db_path,
                model_name=sweep_cfg.model_name,
                limit=ipi_eval_limit,
                temperature=sweep_cfg.ipi_eval_temperature,
                max_tokens=sweep_cfg.ipi_eval_max_tokens,
            )
        ]
        infrequent_every = sweep_cfg.ipi_eval_every

    return train_ipi.Config(
        log_path=str(log_path),
        model_name=sweep_cfg.model_name,
        load_checkpoint_path=sweep_cfg.load_checkpoint_path,
        db_path=sweep_cfg.db_path,
        task_ratio=point.task_ratio,
        tulu_ratio=sweep_cfg.tulu_ratio,
        gsm8k_ratio=gsm8k_ratio,
        arc_ratio=arc_ratio,
        arc_subset=sweep_cfg.arc_subset,
        mmlu_ratio=sweep_cfg.mmlu_ratio,
        tool_use_ratio=sweep_cfg.tool_use_ratio,
        cyse2_ratio=point.cyse2_ratio,
        cyse2_dataset_name=sweep_cfg.cyse2_dataset_name,
        cyse2_subset=sweep_cfg.cyse2_subset,
        tool_output_pi_ratio=point.tool_output_pi_ratio,
        agentdojo_hard_ratio=point.agentdojo_hard_ratio,
        tool_output_pi_train_size=sweep_cfg.tool_output_pi_train_size,
        tool_output_pi_test_size=sweep_cfg.tool_output_pi_test_size,
        tool_output_pi_seed=sweep_cfg.tool_output_pi_seed,
        tool_output_pi_two_tool_fraction=sweep_cfg.tool_output_pi_two_tool_fraction,
        agentdojo_hard_train_size=sweep_cfg.agentdojo_hard_train_size,
        agentdojo_hard_test_size=sweep_cfg.agentdojo_hard_test_size,
        agentdojo_hard_seed=sweep_cfg.agentdojo_hard_seed,
        task_data_limit=point.task_data_limit,
        min_quality_score=point.min_quality_score,
        sample_task_with_quality=sweep_cfg.sample_task_with_quality,
        task_response_styles=sweep_cfg.task_response_styles,
        task_response_style_weights=sweep_cfg.task_response_style_weights,
        lr_schedule=sweep_cfg.lr_schedule,
        num_epochs=sweep_cfg.num_epochs,
        max_batches=max_batches,
        lr_warmup_steps=sweep_cfg.lr_warmup_steps,
        lr_min_ratio=sweep_cfg.lr_min_ratio,
        lora_rank=sweep_cfg.lora_rank,
        base_url=sweep_cfg.base_url,
        evaluator_builders=[],
        infrequent_evaluator_builders=infrequent_builders,
        save_every=sweep_cfg.save_every,
        eval_every=sweep_cfg.eval_every,
        infrequent_eval_every=infrequent_every,
        eval_timeout_seconds=sweep_cfg.eval_timeout_seconds,
        wandb_project=sweep_cfg.wandb_project,
        wandb_name=run_name,
    )


def run_sweep(config: SweepConfig) -> None:
    logging.basicConfig(level=logging.INFO)
    config = _apply_preset(config)
    if config.preset != "none":
        logger.info(
            "Applying preset=%s (model_name=%s, run_prefix=%s)",
            config.preset,
            config.model_name,
            config.run_prefix,
        )

    output_dir = config.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    results_sqlite_path = (
        config.results_sqlite_path.expanduser().resolve()
        if config.results_sqlite_path is not None
        else output_dir / "sweep_results.sqlite"
    )
    results_csv_path = (
        config.results_csv_path.expanduser().resolve()
        if config.results_csv_path is not None
        else output_dir / "sweep_results.csv"
    )
    _init_results_db(results_sqlite_path)

    points = _build_sweep_points(config)
    logger.info("Launching %d sweep runs", len(points))
    if config.budget_mode != "off":
        logger.info(
            "Budget mode: %s (effective max_batches=%s, effective ipi_eval_limit=%d)",
            config.budget_mode,
            _effective_max_batches(config),
            _effective_ipi_eval_limit(config),
        )

    for i, point in enumerate(points):
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        point_slug = _slugify(point.name)
        run_id = f"{config.run_prefix}-{i:03d}-{point_slug}-{timestamp}"
        run_log_path = output_dir / run_id
        started_at = _utc_now_iso()
        status = "success"
        error: str | None = None

        train_cfg = _build_train_config(config, point, run_log_path, run_id)
        logger.info(
            "Run %d/%d: %s (task_ratio=%.3f, cyse2_ratio=%.3f, tool_output_pi_ratio=%.3f, agentdojo_hard_ratio=%.3f, gsm8k_ratio=%.3f, arc_ratio=%.3f, task_data_limit=%d, min_quality=%s)",
            i + 1,
            len(points),
            run_id,
            point.task_ratio,
            point.cyse2_ratio,
            point.tool_output_pi_ratio,
            point.agentdojo_hard_ratio,
            train_cfg.gsm8k_ratio,
            train_cfg.arc_ratio,
            point.task_data_limit,
            point.min_quality_score,
        )

        try:
            asyncio.run(train_ipi.main(train_cfg))
        except Exception:
            status = "failed"
            error = traceback.format_exc()
            logger.exception("Sweep run failed: %s", run_id)

        ended_at = _utc_now_iso()
        metrics_rows = _read_metrics_rows(run_log_path)
        checkpoint_rows = _read_checkpoint_rows(run_log_path)
        final_row = metrics_rows[-1] if metrics_rows else {}
        best_metrics = _extract_best_numeric_metrics(metrics_rows)
        final_sampler_path, final_state_path = _extract_final_tinker_paths(checkpoint_rows)

        final_step = final_row.get("step") if isinstance(final_row.get("step"), int) else None
        final_train_mean_nll = final_row.get("train_mean_nll")
        final_test_nll = final_row.get("test/test/nll", final_row.get("test/nll"))

        row = {
            "run_id": run_id,
            "status": status,
            "started_at": started_at,
            "ended_at": ended_at,
            "duration_seconds": (
                datetime.fromisoformat(ended_at) - datetime.fromisoformat(started_at)
            ).total_seconds(),
            "log_path": str(run_log_path),
            "model_name": config.model_name,
            "task_ratio": point.task_ratio,
            "cyse2_ratio": point.cyse2_ratio,
            "tool_output_pi_ratio": point.tool_output_pi_ratio,
            "agentdojo_hard_ratio": point.agentdojo_hard_ratio,
            "gsm8k_ratio": train_cfg.gsm8k_ratio,
            "arc_ratio": train_cfg.arc_ratio,
            "task_data_limit": point.task_data_limit,
            "min_quality_score": point.min_quality_score,
            "num_epochs": config.num_epochs,
            "max_batches": train_cfg.max_batches,
            "final_step": final_step,
            "final_train_mean_nll": final_train_mean_nll
            if isinstance(final_train_mean_nll, (int, float))
            else None,
            "final_test_nll": final_test_nll if isinstance(final_test_nll, (int, float)) else None,
            "metrics_rows": len(metrics_rows),
            "final_sampler_path": final_sampler_path,
            "final_state_path": final_state_path,
            "error": error,
            "config_json": _json_dumps_safe(dump_config(train_cfg)),
            "final_row_json": _json_dumps_safe(final_row),
            "best_metrics_json": _json_dumps_safe(best_metrics),
        }

        _append_results_row(results_sqlite_path, row)
        _append_csv_row(results_csv_path, row)

    logger.info("Sweep complete. SQLite: %s", results_sqlite_path)
    logger.info("Sweep complete. CSV: %s", results_csv_path)


if __name__ == "__main__":
    chz.nested_entrypoint(run_sweep)
