"""Create 30-day readmission labels from MIMIC-IV admissions data."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import DATA_DIR, MIMIC_IV_DIR, PROJECT_ROOT, ensure_project_dirs
from src.logging_setup import setup_logging

WORKSPACE_ROOT = PROJECT_ROOT.parent
DEFAULT_OUTPUT_PATH = DATA_DIR / "labels.csv"
ADMISSIONS_RELATIVE_PATH = Path("hosp/admissions.csv")
ADMISSION_COLUMNS = ["subject_id", "hadm_id", "admittime", "dischtime"]


def discover_version_dir(dataset_root: Path, required_subdir: str) -> Path | None:
    """Return the newest dataset version directory containing the required subdirectory."""

    if not dataset_root.exists():
        return None

    version_dirs = sorted((path for path in dataset_root.iterdir() if path.is_dir()), reverse=True)
    for version_dir in version_dirs:
        if (version_dir / required_subdir).exists():
            return version_dir
    return None


def default_mimic_iv_dir() -> Path | None:
    """Resolve the default MIMIC-IV directory from project or local PhysioNet layout."""

    if (MIMIC_IV_DIR / "hosp").exists():
        return MIMIC_IV_DIR

    physionet_root = WORKSPACE_ROOT / "physionet.org" / "files" / "mimiciv"
    return discover_version_dir(physionet_root, "hosp")


def resolve_admissions_path(base_dir: Path) -> Path | None:
    """Support both extracted `.csv` and compressed `.csv.gz` admissions files."""

    candidates = (
        base_dir / ADMISSIONS_RELATIVE_PATH,
        base_dir / Path(f"{ADMISSIONS_RELATIVE_PATH}.gz"),
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def load_admissions(file_path: Path) -> pd.DataFrame:
    """Load only the admissions columns needed for readmission labeling."""

    return pd.read_csv(
        file_path,
        usecols=ADMISSION_COLUMNS,
        parse_dates=["admittime", "dischtime"],
    )


def build_readmission_labels(admissions: pd.DataFrame) -> pd.DataFrame:
    """Create a 30-day readmission label for each non-final admission."""

    labeled = admissions.sort_values(
        by=["subject_id", "admittime", "hadm_id"],
        kind="mergesort",
    ).copy()

    labeled["next_admittime"] = labeled.groupby("subject_id", sort=False)["admittime"].shift(-1)

    time_to_next_admission = labeled["next_admittime"] - labeled["dischtime"]
    within_30_days = (
        time_to_next_admission.ge(pd.Timedelta(0))
        & time_to_next_admission.le(pd.Timedelta(days=30))
    )
    labeled["readmission_label"] = within_30_days.astype("int8")

    labeled = labeled[labeled["next_admittime"].notna()].copy()

    return labeled[["subject_id", "hadm_id", "admittime", "dischtime", "readmission_label"]]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="Create 30-day readmission labels from admissions data.")
    parser.add_argument(
        "--mimic-iv-dir",
        type=Path,
        default=default_mimic_iv_dir(),
        help="Base directory for MIMIC-IV tables.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Destination CSV for the readmission labels.",
    )
    return parser.parse_args()


def main() -> None:
    """Generate the readmission label file."""

    ensure_project_dirs()
    args = parse_args()
    logger = setup_logging(name="readmission_labels", log_file="readmission_labels.log")

    if args.mimic_iv_dir is None:
        msg = "Could not find a default MIMIC-IV directory."
        raise FileNotFoundError(msg)

    admissions_path = resolve_admissions_path(args.mimic_iv_dir)
    if admissions_path is None:
        msg = f"Could not find {ADMISSIONS_RELATIVE_PATH} under {args.mimic_iv_dir}."
        raise FileNotFoundError(msg)

    logger.info("Loading admissions data from %s", admissions_path)
    admissions = load_admissions(admissions_path)

    logger.info("Creating 30-day readmission labels")
    labels = build_readmission_labels(admissions)

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    labels.to_csv(args.output_path, index=False)

    logger.info("Saved %s labeled admissions to %s", f"{len(labels):,}", args.output_path)
    print(f"labels shape: {labels.shape}")
    print(f"labels saved to: {args.output_path}")
    print(f"positive labels: {int(labels['readmission_label'].sum()):,}")


if __name__ == "__main__":
    main()
