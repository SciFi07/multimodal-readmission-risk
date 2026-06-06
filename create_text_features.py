"""Preprocess discharge summaries into cleaned admission-level text features."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from src.config import DATA_DIR, ensure_project_dirs
from src.logging_setup import setup_logging

DEFAULT_INPUT_PATH = DATA_DIR / "base_dataset.csv"
DEFAULT_OUTPUT_PATH = DATA_DIR / "text_features.csv"
DEFAULT_CHUNKSIZE = 10_000
MAX_TOKENS = 512

INPUT_COLUMNS = ["hadm_id", "text"]

BOILERPLATE_LINE_PATTERNS = (
    re.compile(r"^discharge summary\b"),
    re.compile(r"^name:"),
    re.compile(r"^admission date:"),
    re.compile(r"^date of birth:"),
)

DISCHARGE_SUMMARY_RE = re.compile(r"\bdischarge summary\b")
PLACEHOLDER_RE = re.compile(r"_+")
WHITESPACE_RE = re.compile(r"\s+")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="Create cleaned discharge-summary text features.")
    parser.add_argument(
        "--input-path",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Admission-level source file containing `hadm_id` and raw note text.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Destination CSV for cleaned text features.",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=DEFAULT_CHUNKSIZE,
        help="Chunk size for streaming the input CSV.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=MAX_TOKENS,
        help="Maximum number of whitespace tokens to keep per note.",
    )
    return parser.parse_args()


def is_boilerplate_line(line: str) -> bool:
    """Return whether a normalized line matches a removable boilerplate pattern."""

    return any(pattern.search(line) for pattern in BOILERPLATE_LINE_PATTERNS)


def truncate_tokens(text: str, max_tokens: int) -> str:
    """Truncate cleaned text to the requested number of whitespace tokens."""

    tokens = text.split()
    if len(tokens) <= max_tokens:
        return text
    return " ".join(tokens[:max_tokens])


def clean_discharge_text(text: str, max_tokens: int) -> str:
    """Lowercase, strip boilerplate, normalize whitespace, and truncate the note."""

    normalized_text = str(text).lower()
    normalized_text = PLACEHOLDER_RE.sub(" ", normalized_text)
    normalized_text = DISCHARGE_SUMMARY_RE.sub(" ", normalized_text)

    kept_lines: list[str] = []
    for raw_line in normalized_text.splitlines():
        line = WHITESPACE_RE.sub(" ", raw_line).strip()
        if not line:
            continue
        if is_boilerplate_line(line):
            continue
        if not re.search(r"[a-z0-9]", line):
            continue
        kept_lines.append(line)

    cleaned_text = WHITESPACE_RE.sub(" ", " ".join(kept_lines)).strip()
    return truncate_tokens(cleaned_text, max_tokens=max_tokens)


def process_chunk(chunk: pd.DataFrame, max_tokens: int) -> pd.DataFrame:
    """Apply note cleaning to a streamed input chunk."""

    processed = chunk.copy()
    processed["cleaned_text"] = processed["text"].fillna("").map(lambda value: clean_discharge_text(value, max_tokens))
    return processed[["hadm_id", "cleaned_text"]]


def main() -> None:
    """Create the cleaned discharge-summary text feature file."""

    ensure_project_dirs()
    args = parse_args()
    logger = setup_logging(name="text_features", log_file="text_features.log")

    if not args.input_path.exists():
        msg = f"Input file not found: {args.input_path}"
        raise FileNotFoundError(msg)

    args.output_path.parent.mkdir(parents=True, exist_ok=True)

    seen_hadm_ids: set[int] = set()
    total_rows = 0

    reader = pd.read_csv(args.input_path, usecols=INPUT_COLUMNS, chunksize=args.chunksize)
    for chunk_index, chunk in enumerate(reader, start=1):
        duplicates = set(chunk["hadm_id"].astype("int64").tolist()) & seen_hadm_ids
        if duplicates:
            msg = "Duplicate hadm_id values found while building text features."
            raise ValueError(msg)
        seen_hadm_ids.update(chunk["hadm_id"].astype("int64").tolist())

        processed_chunk = process_chunk(chunk, max_tokens=args.max_tokens)
        processed_chunk.to_csv(
            args.output_path,
            mode="w" if chunk_index == 1 else "a",
            header=chunk_index == 1,
            index=False,
        )
        total_rows += len(processed_chunk)

        if chunk_index % 10 == 0:
            logger.info("Processed %s chunks and %s notes for text features.", chunk_index, f"{total_rows:,}")

    logger.info("Saved %s cleaned discharge summaries to %s", f"{total_rows:,}", args.output_path)
    print(f"text features shape: ({total_rows}, 2)")
    print(f"text features saved to: {args.output_path}")


if __name__ == "__main__":
    main()
