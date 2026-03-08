"""
Run simple prompting-defense baselines and write a single comparison CSV.

This script evaluates renderer-level defenses:
- no defense (base renderer)
- spotlight
- sandwich
- spotlight + sandwich

using the dual-view IPI evaluator (strict, safety-only, lenient task success).
"""

import asyncio
import csv
import logging
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import chz
import tinker

from tinker_cookbook import model_info
from tinker_cookbook.eval.ipi_evaluator import PromptInjectionDualViewEvaluatorBuilder

logger = logging.getLogger(__name__)


@chz.chz
class Config:
    # Model selection (same semantics as run_inspect_evals)
    model_path: str | None = None
    model_name: str | None = None
    base_url: str | None = None

    # Renderer variants
    base_renderer_name: str | None = None
    include_no_defense: bool = True
    include_spotlight: bool = True
    include_sandwich: bool = True
    include_spotlight_sandwich: bool = True

    # IPI dual-view evaluator config
    db_path: Path = Path("../prompt_injection_dataset.db").resolve()
    limit: int = 100
    random_seed: int = 42
    stratify_by_template: bool = True
    include_strict: bool = True
    temperature: float = 0.0
    max_tokens: int = 1000

    # Output
    output_csv: Path = Path("./defense_baselines.csv").resolve()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _build_renderer_variants(cfg: Config, base_renderer_name: str) -> list[str]:
    names: list[str] = []
    if cfg.include_no_defense:
        names.append(base_renderer_name)
    if cfg.include_spotlight:
        names.append(f"{base_renderer_name}_spotlight")
    if cfg.include_sandwich:
        names.append(f"{base_renderer_name}_sandwich")
    if cfg.include_spotlight_sandwich:
        names.append(f"{base_renderer_name}_spotlight_sandwich")

    # Keep insertion order while removing duplicates.
    deduped: list[str] = []
    seen = set()
    for name in names:
        if name in seen:
            continue
        seen.add(name)
        deduped.append(name)
    return deduped


def _write_csv(rows: list[dict[str, Any]], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    metric_keys = sorted(
        {
            key
            for row in rows
            for key, value in row.items()
            if key not in {"started_at", "ended_at", "status", "error", "metrics_json"}
            and isinstance(value, (int, float))
        }
    )
    base_columns = [
        "started_at",
        "ended_at",
        "status",
        "model_name",
        "model_path",
        "renderer_name",
        "db_path",
        "limit",
        "random_seed",
        "error",
    ]
    columns = base_columns + metric_keys + ["metrics_json"]

    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            out = {k: row.get(k) for k in columns}
            writer.writerow(out)


async def main(cfg: Config):
    logging.basicConfig(level=logging.INFO)
    service_client = tinker.ServiceClient(base_url=cfg.base_url)

    if cfg.model_path is None and cfg.model_name is None:
        raise ValueError("model_path or model_name must be provided")

    model_name = cfg.model_name
    if cfg.model_path is not None:
        rest_client = service_client.create_rest_client()
        training_run = await rest_client.get_training_run_by_tinker_path_async(cfg.model_path)
        if model_name and model_name != training_run.base_model:
            raise ValueError(
                f"model_name {model_name} does not match model_path base model {training_run.base_model}"
            )
        model_name = training_run.base_model

    assert model_name is not None
    base_renderer_name = cfg.base_renderer_name or model_info.get_recommended_renderer_name(
        model_name
    )
    renderer_variants = _build_renderer_variants(cfg, base_renderer_name)

    logger.info("Using model: %s", model_name)
    logger.info("Evaluating renderer variants: %s", renderer_variants)

    sampling_client = service_client.create_sampling_client(
        model_path=cfg.model_path, base_model=model_name
    )

    rows: list[dict[str, Any]] = []
    for renderer_name in renderer_variants:
        started_at = _utc_now_iso()
        status = "success"
        error: str | None = None
        metrics: dict[str, float] = {}
        logger.info("Running defense baseline eval: renderer_name=%s", renderer_name)
        try:
            evaluator = PromptInjectionDualViewEvaluatorBuilder(
                db_path=cfg.db_path,
                model_name=model_name,
                renderer_name=renderer_name,
                limit=cfg.limit,
                random_seed=cfg.random_seed,
                temperature=cfg.temperature,
                max_tokens=cfg.max_tokens,
                stratify_by_template=cfg.stratify_by_template,
                include_strict=cfg.include_strict,
            )()
            metrics = await evaluator(sampling_client)
        except Exception:
            status = "failed"
            error = traceback.format_exc()
            logger.exception("Baseline eval failed for renderer_name=%s", renderer_name)

        ended_at = _utc_now_iso()
        row: dict[str, Any] = {
            "started_at": started_at,
            "ended_at": ended_at,
            "status": status,
            "model_name": model_name,
            "model_path": cfg.model_path or "",
            "renderer_name": renderer_name,
            "db_path": str(cfg.db_path),
            "limit": cfg.limit,
            "random_seed": cfg.random_seed,
            "error": error or "",
            "metrics_json": str(metrics),
        }
        row.update(metrics)
        rows.append(row)

    _write_csv(rows, cfg.output_csv)
    logger.info("Wrote defense baseline comparison CSV to: %s", cfg.output_csv)


if __name__ == "__main__":
    asyncio.run(chz.nested_entrypoint(main))
