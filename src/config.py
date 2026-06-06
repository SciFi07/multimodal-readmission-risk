"""Project-wide filesystem configuration."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

MIMIC_IV_DIR = RAW_DIR / "mimiciv"
MIMIC_IV_NOTE_DIR = RAW_DIR / "mimiciv-note"

MODELS_DIR = OUTPUTS_DIR / "models"
FIGURES_DIR = OUTPUTS_DIR / "figures"
LOGS_DIR = OUTPUTS_DIR / "logs"


def ensure_project_dirs() -> None:
    """Create the common project directories if they do not already exist."""

    for directory in (
        DATA_DIR,
        NOTEBOOKS_DIR,
        OUTPUTS_DIR,
        RAW_DIR,
        INTERIM_DIR,
        PROCESSED_DIR,
        MIMIC_IV_DIR,
        MIMIC_IV_NOTE_DIR,
        MODELS_DIR,
        FIGURES_DIR,
        LOGS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
