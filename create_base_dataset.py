"""Build a clean admission-level base dataset for readmission modeling."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import DATA_DIR, MIMIC_IV_DIR, MIMIC_IV_NOTE_DIR, PROJECT_ROOT, ensure_project_dirs
from src.logging_setup import setup_logging

WORKSPACE_ROOT = PROJECT_ROOT.parent
DEFAULT_OUTPUT_PATH = DATA_DIR / "base_dataset.csv"
DEFAULT_LABELS_PATH = DATA_DIR / "labels.csv"

PATIENTS_RELATIVE_PATH = Path("hosp/patients.csv")
ADMISSIONS_RELATIVE_PATH = Path("hosp/admissions.csv")
DISCHARGE_RELATIVE_PATH = Path("note/discharge.csv")

PATIENT_COLUMNS = ["subject_id", "anchor_age", "anchor_year"]
ADMISSION_COLUMNS = [
    "subject_id",
    "hadm_id",
    "admittime",
    "dischtime",
    "deathtime",
    "admission_type",
    "admit_provider_id",
    "admission_location",
    "discharge_location",
    "insurance",
    "language",
    "marital_status",
    "race",
    "edregtime",
    "edouttime",
    "hospital_expire_flag",
]
DISCHARGE_COLUMNS = ["note_id", "subject_id", "hadm_id", "note_type", "note_seq", "charttime", "storetime", "text"]


def discover_version_dir(dataset_root: Path, required_subdir: str) -> Path | None:
    """Return the newest dataset version directory containing the required subdirectory."""

    if not dataset_root.exists():
        return None

    version_dirs = sorted((path for path in dataset_root.iterdir() if path.is_dir()), reverse=True)
    for version_dir in version_dirs:
        if (version_dir / required_subdir).exists():
            return version_dir
    return None


def default_dataset_dirs() -> dict[str, Path | None]:
    """Resolve the default MIMIC-IV and MIMIC-IV-NOTE directories."""

    physionet_root = WORKSPACE_ROOT / "physionet.org" / "files"
    mimic_iv_dir = MIMIC_IV_DIR if (MIMIC_IV_DIR / "hosp").exists() else discover_version_dir(physionet_root / "mimiciv", "hosp")
    mimic_iv_note_dir = (
        MIMIC_IV_NOTE_DIR
        if (MIMIC_IV_NOTE_DIR / "note").exists()
        else discover_version_dir(physionet_root / "mimic-iv-note", "note")
    )

    return {
        "mimiciv": mimic_iv_dir,
        "mimiciv_note": mimic_iv_note_dir,
    }


def resolve_csv_path(base_dir: Path, relative_path: Path) -> Path | None:
    """Support both extracted `.csv` and compressed `.csv.gz` tables."""

    candidates = (base_dir / relative_path, base_dir / Path(f"{relative_path}.gz"))
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    defaults = default_dataset_dirs()

    parser = argparse.ArgumentParser(description="Create a clean admission-level base dataset.")
    parser.add_argument(
        "--mimic-iv-dir",
        type=Path,
        default=defaults["mimiciv"],
        help="Base directory for MIMIC-IV tables.",
    )
    parser.add_argument(
        "--mimic-iv-note-dir",
        type=Path,
        default=defaults["mimiciv_note"],
        help="Base directory for MIMIC-IV-NOTE tables.",
    )
    parser.add_argument(
        "--labels-path",
        type=Path,
        default=DEFAULT_LABELS_PATH,
        help="CSV containing the readmission labels.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Destination CSV for the cleaned admission dataset.",
    )
    parser.add_argument(
        "--discharge-chunksize",
        type=int,
        default=25000,
        help="Chunk size for filtering discharge notes.",
    )
    return parser.parse_args()


def load_patients(file_path: Path) -> pd.DataFrame:
    """Load the patient columns needed to compute age at admission."""

    return pd.read_csv(file_path, usecols=PATIENT_COLUMNS)


def load_admissions(file_path: Path) -> pd.DataFrame:
    """Load admissions and parse the relevant datetime columns."""

    return pd.read_csv(
        file_path,
        usecols=ADMISSION_COLUMNS,
        parse_dates=["admittime", "dischtime", "deathtime", "edregtime", "edouttime"],
    )


def load_labels(file_path: Path) -> pd.DataFrame:
    """Load the previously generated readmission labels."""

    return pd.read_csv(
        file_path,
        usecols=["subject_id", "hadm_id", "readmission_label"],
    )


def load_filtered_discharge_notes(file_path: Path, hadm_ids: set[int], chunksize: int, logger) -> pd.DataFrame:
    """Load only discharge summaries for admissions retained after structured-data filtering."""

    filtered_chunks: list[pd.DataFrame] = []
    total_matches = 0

    reader = pd.read_csv(
        file_path,
        usecols=DISCHARGE_COLUMNS,
        chunksize=chunksize,
    )
    for chunk_index, chunk in enumerate(reader, start=1):
        matched_chunk = chunk[chunk["hadm_id"].isin(hadm_ids)].copy()
        if not matched_chunk.empty:
            filtered_chunks.append(matched_chunk)
            total_matches += len(matched_chunk)

        if chunk_index % 10 == 0:
            logger.info("Scanned %s discharge-note chunks; matched %s admissions so far.", chunk_index, f"{total_matches:,}")

    if not filtered_chunks:
        return pd.DataFrame(columns=DISCHARGE_COLUMNS)

    return pd.concat(filtered_chunks, ignore_index=True)


def build_base_dataset(
    patients: pd.DataFrame,
    admissions: pd.DataFrame,
    labels: pd.DataFrame,
    discharge_notes: pd.DataFrame,
) -> pd.DataFrame:
    """Join structured admissions, labels, and discharge summaries into one row per admission."""

    base = admissions.merge(labels, on=["subject_id", "hadm_id"], how="inner")
    base = base.merge(patients, on="subject_id", how="left")

    admission_year = base["admittime"].dt.year
    base["age_at_admission"] = base["anchor_age"] + (admission_year - base["anchor_year"])

    base = base[base["age_at_admission"] >= 18].copy()
    base = base[base["hospital_expire_flag"] == 0].copy()

    base = base.drop(columns=["anchor_age", "anchor_year"])
    base = base.merge(discharge_notes, on=["subject_id", "hadm_id"], how="inner")
    base = base.sort_values(by=["subject_id", "admittime", "hadm_id"], kind="mergesort").reset_index(drop=True)

    if not base["hadm_id"].is_unique:
        msg = "Base dataset contains duplicate admissions after the discharge-note join."
        raise ValueError(msg)

    return base


def main() -> None:
    """Create the cleaned admission-level base dataset."""

    ensure_project_dirs()
    args = parse_args()
    logger = setup_logging(name="base_dataset", log_file="base_dataset.log")

    if args.mimic_iv_dir is None:
        msg = "Could not find a default MIMIC-IV directory."
        raise FileNotFoundError(msg)
    if args.mimic_iv_note_dir is None:
        msg = "Could not find a default MIMIC-IV-NOTE directory."
        raise FileNotFoundError(msg)
    if not args.labels_path.exists():
        msg = f"Labels file not found: {args.labels_path}"
        raise FileNotFoundError(msg)

    patients_path = resolve_csv_path(args.mimic_iv_dir, PATIENTS_RELATIVE_PATH)
    admissions_path = resolve_csv_path(args.mimic_iv_dir, ADMISSIONS_RELATIVE_PATH)
    discharge_path = resolve_csv_path(args.mimic_iv_note_dir, DISCHARGE_RELATIVE_PATH)

    if patients_path is None:
        msg = f"Could not find {PATIENTS_RELATIVE_PATH} under {args.mimic_iv_dir}."
        raise FileNotFoundError(msg)
    if admissions_path is None:
        msg = f"Could not find {ADMISSIONS_RELATIVE_PATH} under {args.mimic_iv_dir}."
        raise FileNotFoundError(msg)
    if discharge_path is None:
        msg = f"Could not find {DISCHARGE_RELATIVE_PATH} under {args.mimic_iv_note_dir}."
        raise FileNotFoundError(msg)

    logger.info("Loading patients from %s", patients_path)
    patients = load_patients(patients_path)

    logger.info("Loading admissions from %s", admissions_path)
    admissions = load_admissions(admissions_path)

    logger.info("Loading labels from %s", args.labels_path)
    labels = load_labels(args.labels_path)

    structured_base = admissions.merge(labels, on=["subject_id", "hadm_id"], how="inner")
    structured_base = structured_base.merge(patients, on="subject_id", how="left")
    structured_base["age_at_admission"] = structured_base["anchor_age"] + (
        structured_base["admittime"].dt.year - structured_base["anchor_year"]
    )
    structured_base = structured_base[structured_base["age_at_admission"] >= 18].copy()
    structured_base = structured_base[structured_base["hospital_expire_flag"] == 0].copy()

    hadm_ids = set(structured_base["hadm_id"].astype(int).tolist())
    logger.info("Loading discharge summaries for %s filtered admissions", f"{len(hadm_ids):,}")
    discharge_notes = load_filtered_discharge_notes(discharge_path, hadm_ids, args.discharge_chunksize, logger)

    logger.info("Joining admissions, labels, patients, and discharge notes")
    base_dataset = build_base_dataset(patients, admissions, labels, discharge_notes)

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    base_dataset.to_csv(args.output_path, index=False)

    logger.info("Saved %s rows to %s", f"{len(base_dataset):,}", args.output_path)
    print(f"base dataset shape: {base_dataset.shape}")
    print(f"base dataset saved to: {args.output_path}")
    print(f"positive labels: {int(base_dataset['readmission_label'].sum()):,}")


if __name__ == "__main__":
    main()
