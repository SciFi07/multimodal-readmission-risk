"""Load and inspect key MIMIC-IV and MIMIC-IV-NOTE tables."""

from __future__ import annotations

import argparse
import gzip
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from src.config import MIMIC_IV_DIR, MIMIC_IV_NOTE_DIR, OUTPUTS_DIR, PROJECT_ROOT, ensure_project_dirs
from src.logging_setup import setup_logging


@dataclass(frozen=True)
class TableSpec:
    """Metadata for a table that should be loaded or inspected."""

    name: str
    dataset: str
    relative_path: Path
    count_strategy: str = "newline"
    read_csv_kwargs: dict[str, Any] = field(default_factory=dict)


TABLE_SPECS = (
    TableSpec("patients", "mimiciv", Path("hosp/patients.csv")),
    TableSpec("admissions", "mimiciv", Path("hosp/admissions.csv")),
    TableSpec("diagnoses_icd", "mimiciv", Path("hosp/diagnoses_icd.csv")),
    TableSpec(
        "labevents",
        "mimiciv",
        Path("hosp/labevents.csv"),
        read_csv_kwargs={"dtype": {"order_provider_id": "string"}},
    ),
    TableSpec("prescriptions", "mimiciv", Path("hosp/prescriptions.csv")),
    TableSpec("icustays", "mimiciv", Path("icu/icustays.csv")),
    TableSpec("discharge", "mimiciv-note", Path("note/discharge.csv"), count_strategy="pandas"),
)

TABLE_NAME_SET = {table.name for table in TABLE_SPECS}
WORKSPACE_ROOT = PROJECT_ROOT.parent
DEFAULT_SAMPLE_DIR = OUTPUTS_DIR / "debug_samples"


def discover_version_dir(dataset_root: Path, required_subdir: str) -> Path | None:
    """Return the newest available version directory for a dataset."""

    if not dataset_root.exists():
        return None

    version_dirs = sorted((path for path in dataset_root.iterdir() if path.is_dir()), reverse=True)
    for version_dir in version_dirs:
        if (version_dir / required_subdir).exists():
            return version_dir
    return None


def default_base_dirs() -> dict[str, Path | None]:
    """Resolve default locations for MIMIC-IV and MIMIC-IV-NOTE."""

    physionet_root = WORKSPACE_ROOT / "physionet.org" / "files"
    configured_mimic_iv = MIMIC_IV_DIR if (MIMIC_IV_DIR / "hosp").exists() else None
    configured_mimic_iv_note = MIMIC_IV_NOTE_DIR if (MIMIC_IV_NOTE_DIR / "note").exists() else None

    return {
        "mimiciv": configured_mimic_iv or discover_version_dir(physionet_root / "mimiciv", "hosp"),
        "mimiciv-note": configured_mimic_iv_note or discover_version_dir(physionet_root / "mimic-iv-note", "note"),
    }


def resolve_table_path(base_dir: Path, relative_path: Path) -> Path | None:
    """Support both extracted `.csv` files and compressed `.csv.gz` files."""

    candidates = (base_dir / relative_path, base_dir / Path(f"{relative_path}.gz"))
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def inspect_table_columns(file_path: Path, read_csv_kwargs: dict[str, Any] | None = None) -> list[str]:
    """Read only the header row to discover columns."""

    return list(pd.read_csv(file_path, nrows=0, **(read_csv_kwargs or {})).columns)


def should_stream(file_path: Path, threshold_mb: int) -> bool:
    """Choose chunked reading for compressed or large files."""

    threshold_bytes = threshold_mb * 1024 * 1024
    return file_path.suffix == ".gz" or file_path.stat().st_size >= threshold_bytes


def iter_table_chunks(
    file_path: Path,
    chunksize: int,
    read_csv_kwargs: dict[str, Any] | None = None,
) -> Iterable[pd.DataFrame]:
    """Yield table chunks using pandas for memory-efficient processing."""

    return pd.read_csv(file_path, chunksize=chunksize, **(read_csv_kwargs or {}))


def open_binary(file_path: Path):
    """Open a CSV file in binary mode, with gzip support when needed."""

    if file_path.suffix == ".gz":
        return gzip.open(file_path, "rb")
    return file_path.open("rb")


def read_sample_rows(
    file_path: Path,
    sample_size: int,
    read_csv_kwargs: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Read only a small number of rows for debugging."""

    if sample_size <= 0:
        return pd.DataFrame()
    return pd.read_csv(file_path, nrows=sample_size, **(read_csv_kwargs or {})).copy()


def count_rows_by_newlines(
    file_path: Path,
    table_name: str,
    logger,
    chunk_bytes: int = 8 * 1024 * 1024,
    progress_every_rows: int = 5_000_000,
) -> int:
    """Fast exact row count for CSVs that do not contain embedded newlines."""

    logger.info("Counting rows for %s with a fast scan. Large files may still take a little while.", table_name)

    newline_count = 0
    last_byte_was_newline = True
    next_progress_mark = progress_every_rows
    saw_bytes = False

    with open_binary(file_path) as handle:
        while chunk := handle.read(chunk_bytes):
            saw_bytes = True
            newline_count += chunk.count(b"\n")
            last_byte_was_newline = chunk.endswith(b"\n")

            current_rows = max(newline_count - 1, 0)
            if current_rows >= next_progress_mark:
                logger.info("%s rows counted so far for %s...", f"{current_rows:,}", table_name)
                while current_rows >= next_progress_mark:
                    next_progress_mark += progress_every_rows

    if not saw_bytes:
        return 0

    total_lines = newline_count if last_byte_was_newline else newline_count + 1
    return max(total_lines - 1, 0)


def count_rows_with_pandas(
    file_path: Path,
    chunksize: int,
    table_name: str,
    logger,
    read_csv_kwargs: dict[str, Any] | None = None,
    progress_every_rows: int = 100_000,
) -> int:
    """Fallback exact row count for CSVs that may contain embedded newlines."""

    logger.info("Counting rows for %s with pandas chunking.", table_name)

    total_rows = 0
    next_progress_mark = progress_every_rows

    for chunk in iter_table_chunks(file_path, chunksize, read_csv_kwargs=read_csv_kwargs):
        total_rows += len(chunk)
        if total_rows >= next_progress_mark:
            logger.info("%s rows counted so far for %s...", f"{total_rows:,}", table_name)
            while total_rows >= next_progress_mark:
                next_progress_mark += progress_every_rows

    return total_rows


def inspect_and_sample_table(
    table_name: str,
    file_path: Path,
    sample_size: int,
    chunksize: int,
    large_file_threshold_mb: int,
    count_strategy: str,
    logger,
    read_csv_kwargs: dict[str, Any] | None = None,
) -> tuple[int, list[str], pd.DataFrame, str]:
    """Inspect a CSV and capture a small sample without excessive memory use."""

    columns = inspect_table_columns(file_path, read_csv_kwargs=read_csv_kwargs)

    if not should_stream(file_path, large_file_threshold_mb):
        dataframe = pd.read_csv(file_path, **(read_csv_kwargs or {}))
        return len(dataframe), columns, dataframe.head(sample_size).copy(), "full"

    sample_df = read_sample_rows(file_path, sample_size, read_csv_kwargs=read_csv_kwargs)

    if count_strategy == "pandas":
        total_rows = count_rows_with_pandas(
            file_path=file_path,
            chunksize=chunksize,
            table_name=table_name,
            logger=logger,
            read_csv_kwargs=read_csv_kwargs,
        )
        return total_rows, columns, sample_df, "chunked"

    total_rows = count_rows_by_newlines(
        file_path=file_path,
        table_name=table_name,
        logger=logger,
    )
    return total_rows, columns, sample_df, "fast-count"


def save_sample(sample_df: pd.DataFrame, output_dir: Path, table_name: str) -> Path:
    """Write a debug sample to disk."""

    output_dir.mkdir(parents=True, exist_ok=True)
    sample_path = output_dir / f"{table_name}_sample.csv"
    sample_df.to_csv(sample_path, index=False)
    return sample_path


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""

    defaults = default_base_dirs()

    parser = argparse.ArgumentParser(
        description="Inspect core MIMIC-IV and MIMIC-IV-NOTE tables and save debug samples.",
    )
    parser.add_argument(
        "--mimic-iv-dir",
        type=Path,
        default=defaults["mimiciv"],
        help="Base directory for MIMIC-IV tables.",
    )
    parser.add_argument(
        "--mimic-iv-note-dir",
        type=Path,
        default=defaults["mimiciv-note"],
        help="Base directory for MIMIC-IV-NOTE tables.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=1000,
        help="Number of rows to save per table for debugging.",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=100_000,
        help="Chunk size to use when streaming large CSV files.",
    )
    parser.add_argument(
        "--large-file-threshold-mb",
        type=int,
        default=100,
        help="Files at or above this size are streamed in chunks.",
    )
    parser.add_argument(
        "--sample-output-dir",
        type=Path,
        default=DEFAULT_SAMPLE_DIR,
        help="Directory where sample CSV files are written.",
    )
    parser.add_argument(
        "--tables",
        nargs="*",
        choices=sorted(TABLE_NAME_SET),
        help="Optional subset of tables to inspect.",
    )
    return parser.parse_args()


def print_table_summary(table_name: str, row_count: int, columns: list[str], mode: str, sample_path: Path) -> None:
    """Print the requested table summary."""

    print(f"{table_name}: shape=({row_count}, {len(columns)}) | mode={mode}")
    print(f"{table_name} columns: {columns}")
    print(f"{table_name} sample saved to: {sample_path}")


def selected_tables(table_names: list[str] | None) -> tuple[TableSpec, ...]:
    """Return the tables that should be processed."""

    if not table_names:
        return TABLE_SPECS
    requested = set(table_names)
    return tuple(table for table in TABLE_SPECS if table.name in requested)


def main() -> None:
    """Load requested tables, print summary info, and save debug samples."""

    ensure_project_dirs()
    args = parse_args()
    logger = setup_logging(name="mimic_loader", log_file="mimic_loader.log")

    base_dirs = {
        "mimiciv": args.mimic_iv_dir,
        "mimiciv-note": args.mimic_iv_note_dir,
    }

    for dataset_name, base_dir in base_dirs.items():
        if base_dir is None:
            logger.warning("No base directory found for %s.", dataset_name)
        else:
            logger.info("Using %s directory: %s", dataset_name, base_dir)

    for table in selected_tables(args.tables):
        base_dir = base_dirs[table.dataset]
        if base_dir is None:
            logger.warning("Skipping %s because no %s directory is configured.", table.name, table.dataset)
            continue

        file_path = resolve_table_path(base_dir, table.relative_path)
        if file_path is None:
            logger.warning("Skipping %s because %s was not found under %s.", table.name, table.relative_path, base_dir)
            continue

        logger.info("Inspecting %s from %s", table.name, file_path)
        row_count, columns, sample_df, mode = inspect_and_sample_table(
            table_name=table.name,
            file_path=file_path,
            sample_size=args.sample_size,
            chunksize=args.chunksize,
            large_file_threshold_mb=args.large_file_threshold_mb,
            count_strategy=table.count_strategy,
            logger=logger,
            read_csv_kwargs=table.read_csv_kwargs,
        )
        sample_path = save_sample(sample_df, args.sample_output_dir, table.name)
        print_table_summary(table.name, row_count, columns, mode, sample_path)


if __name__ == "__main__":
    main()
