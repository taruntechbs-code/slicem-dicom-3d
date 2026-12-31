"""Workspace resolution and publication for benchmark summaries."""

import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from app import config
from app.validation.metrics import TARGETS

RUN_ID = re.compile(r"[a-zA-Z0-9_-]+")
CSV_FIELDS = (
    "case_id", "case_name", "structure_name", "id", "engine", "requested_engine", "dice",
    "msd_mm", "hd95_mm", "vol_err_pct", "vol_gt_mm3", "vol_pred_mm3", "runtime_sec",
    "peak_vram_mb", "memory_status", "metric_status", "passed_all_targets", "misses",
)


class _SavedRow(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True, allow_inf_nan=False)

    case_id: str
    case_name: str
    structure_name: str
    engine: str
    dice: float | None
    msd_mm: float | None
    hd95_mm: float | None
    vol_err_pct: float | None
    runtime_sec: float
    peak_vram_mb: float | None
    passed_all_targets: bool
    misses: list[str]


class _SavedSummary(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True, allow_inf_nan=False)

    run_id: str
    created_at: str
    mode: str
    engine: str
    targets: dict[str, float]
    total_cases: int = Field(ge=0)
    passed_cases: int = Field(ge=0)
    overall_pass_rate: float = Field(ge=0, le=100)
    rows: list[_SavedRow]
    misses_summary: list[dict]


def benchmark_directory(output_base_dir: Path | None = None) -> Path:
    """Resolve the caller's override or the active workspace at use time."""
    base = Path(output_base_dir) if output_base_dir is not None else config.WORKSPACE_DIR
    return base / "benchmarks"


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def publish_summary(
    summary: dict, created_at: datetime, output_base_dir: Path | None, save_in_workspace: bool
) -> dict:
    """Publish the summary last, using its presence as the completed-write marker.

    An explicit destination always persists the run. With no destination,
    save_in_workspace=False returns an in-memory result.
    """
    directory = benchmark_directory(output_base_dir) if output_base_dir is not None or save_in_workspace else None
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=True)

    while True:
        stamp = created_at.strftime("%Y%m%d-%H%M%S")
        summary["run_id"] = f"BENCH-{summary['mode'].upper()}-{stamp}-{uuid4().hex[:16]}"
        if directory is None:
            return summary
        run_dir = directory / summary["run_id"]
        try:
            run_dir.mkdir()
        except FileExistsError:
            continue
        break

    try:
        with TemporaryDirectory(prefix=".publish-", dir=run_dir) as staging:
            stage = Path(staging)
            with (stage / "results.csv").open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=CSV_FIELDS, extrasaction="ignore")
                writer.writeheader()
                for row in summary["rows"]:
                    writer.writerow({**row, "misses": " | ".join(row["misses"])})
            (stage / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
            (stage / "results.csv").replace(run_dir / "results.csv")
            (stage / "summary.json").replace(run_dir / "summary.json")
    except (OSError, ValueError):
        # Leave completed artifacts alone if a later cleanup step fails.
        if not (run_dir / "summary.json").is_file():
            (run_dir / "results.csv").unlink(missing_ok=True)
            run_dir.rmdir()
        raise
    return summary


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("Non-finite JSON value")
    return value


def read_summary(run_dir: Path) -> dict | None:
    """Load a completed, compatible summary, including the previous JSON format."""
    path = run_dir / "summary.json"
    if not RUN_ID.fullmatch(run_dir.name) or run_dir.is_symlink() or path.is_symlink():
        return None
    try:
        summary = json.loads(path.read_text(encoding="utf-8"), parse_float=_finite_float, parse_constant=_finite_float)
        parsed = _SavedSummary.model_validate(summary)
    except (OSError, ValueError):
        return None
    if (
        parsed.run_id != run_dir.name or parsed.passed_cases > parsed.total_cases
        or TARGETS.keys() - parsed.targets.keys() or (parsed.passed_cases > 0 and not parsed.rows)
        or (parsed.total_cases == 0 and parsed.overall_pass_rate != 0)
    ):
        return None
    # Legacy summaries have no status and are accepted if the complete legacy payload is readable.
    if "status" in summary:
        cases = summary.get("cases")
        if (
            not isinstance(cases, list) or len(cases) != parsed.total_cases
            or any(not isinstance(case, dict) or case.get("status") not in (
                "passed", "failed", "rejected", "processing_failed",
            ) for case in cases)
            or sum(case["status"] == "passed" for case in cases) != parsed.passed_cases
        ):
            return None
        evaluated = sum(case["status"] in ("passed", "failed") for case in cases)
        expected_status = "completed" if cases and evaluated == len(cases) else "partial" if evaluated else "failed"
        if summary["status"] != expected_status or (evaluated and not parsed.rows):
            return None
    return summary
