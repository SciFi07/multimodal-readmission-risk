"""Create admission-level structured features from MIMIC-IV."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_DIR, MIMIC_IV_DIR, PROJECT_ROOT, ensure_project_dirs
from src.logging_setup import setup_logging

WORKSPACE_ROOT = PROJECT_ROOT.parent
DEFAULT_COHORT_PATH = DATA_DIR / "base_dataset.csv"
DEFAULT_OUTPUT_PATH = DATA_DIR / "structured_features.csv"

PATIENTS_RELATIVE_PATH = Path("hosp/patients.csv")
ADMISSIONS_RELATIVE_PATH = Path("hosp/admissions.csv")
DIAGNOSES_RELATIVE_PATH = Path("hosp/diagnoses_icd.csv")
LABEVENTS_RELATIVE_PATH = Path("hosp/labevents.csv")
PRESCRIPTIONS_RELATIVE_PATH = Path("hosp/prescriptions.csv")
ICUSTAYS_RELATIVE_PATH = Path("icu/icustays.csv")
DLABITEMS_RELATIVE_PATH = Path("hosp/d_labitems.csv")

PATIENT_COLUMNS = ["subject_id", "gender", "anchor_age", "anchor_year"]
ADMISSION_COLUMNS = ["subject_id", "hadm_id", "admittime", "dischtime", "admission_type"]
DIAGNOSIS_COLUMNS = ["hadm_id", "icd_code", "icd_version"]
LAB_COLUMNS = ["hadm_id", "itemid", "valuenum", "flag"]
PRESCRIPTION_COLUMNS = ["hadm_id"]
ICUSTAY_COLUMNS = ["hadm_id"]
DLABITEM_COLUMNS = ["itemid", "label", "fluid", "category"]

LAB_DEFINITIONS = {
    "creatinine": {
        "labels": {"Creatinine"},
        "fluid": {"Blood"},
        "categories": {"Chemistry"},
    },
    "hemoglobin": {
        "labels": {"Hemoglobin"},
        "fluid": {"Blood"},
        "categories": {"Hematology", "Blood Gas", "Chemistry"},
    },
    "potassium": {
        "labels": {"Potassium"},
        "fluid": {"Blood"},
        "categories": {"Chemistry", "Blood Gas"},
    },
    "sodium": {
        "labels": {"Sodium"},
        "fluid": {"Blood"},
        "categories": {"Chemistry"},
    },
    "platelet_count": {
        "labels": {"Platelet Count"},
        "fluid": {"Blood"},
        "categories": {"Hematology", "Chemistry"},
    },
    "white_blood_cell_count": {
        "labels": {"White Blood Cells"},
        "fluid": {"Blood"},
        "categories": {"Hematology", "Chemistry"},
    },
    "glucose": {
        "labels": {"Glucose"},
        "fluid": {"Blood"},
        "categories": {"Chemistry", "Blood Gas"},
    },
    "bun": {
        "labels": {"Urea Nitrogen"},
        "fluid": {"Blood"},
        "categories": {"Chemistry"},
    },
}

CHARLSON_WEIGHTS = {
    "myocardial_infarction": 1,
    "congestive_heart_failure": 1,
    "peripheral_vascular_disease": 1,
    "cerebrovascular_disease": 1,
    "dementia": 1,
    "chronic_pulmonary_disease": 1,
    "rheumatic_disease": 1,
    "peptic_ulcer_disease": 1,
    "mild_liver_disease": 1,
    "diabetes_without_complication": 1,
    "diabetes_with_complication": 2,
    "hemiplegia_or_paraplegia": 2,
    "renal_disease": 2,
    "malignancy": 2,
    "moderate_or_severe_liver_disease": 3,
    "metastatic_solid_tumor": 6,
    "hiv_aids": 6,
}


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


def resolve_csv_path(base_dir: Path, relative_path: Path) -> Path | None:
    """Support both extracted `.csv` and compressed `.csv.gz` tables."""

    candidates = (base_dir / relative_path, base_dir / Path(f"{relative_path}.gz"))
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def expand_numeric_range(start: int, end: int, width: int = 3) -> tuple[str, ...]:
    """Expand an inclusive numeric ICD prefix range."""

    return tuple(f"{value:0{width}d}" for value in range(start, end + 1))


def expand_alphanumeric_range(start: str, end: str) -> tuple[str, ...]:
    """Expand an inclusive ICD prefix range with a shared alphabetic prefix."""

    alpha_prefix = "".join(char for char in start if char.isalpha())
    start_digits = "".join(char for char in start if char.isdigit())
    end_digits = "".join(char for char in end if char.isdigit())
    width = len(start_digits)

    return tuple(f"{alpha_prefix}{value:0{width}d}" for value in range(int(start_digits), int(end_digits) + 1))


ICD9_PREFIXES = {
    "myocardial_infarction": ("410", "412"),
    "congestive_heart_failure": (
        "39891",
        "40201",
        "40211",
        "40291",
        "40401",
        "40403",
        "40411",
        "40413",
        "40491",
        "40493",
        "4254",
        "4255",
        "4257",
        "4258",
        "4259",
        "428",
    ),
    "peripheral_vascular_disease": ("0930", "4373", "440", "441", "4431", "4432", "4438", "4439", "4471", "5571", "5579", "V434"),
    "cerebrovascular_disease": ("36234",) + expand_numeric_range(430, 438),
    "dementia": ("290", "2941", "3312"),
    "chronic_pulmonary_disease": ("4168", "4169") + expand_numeric_range(490, 505) + ("5064",),
    "rheumatic_disease": ("4465", "7100", "7101", "7102", "7103", "7104", "7140", "7141", "7142", "7148", "725"),
    "peptic_ulcer_disease": expand_numeric_range(531, 534),
    "mild_liver_disease": ("07022", "07023", "07032", "07033", "07044", "07054", "0706", "0709", "570", "571", "5733", "5734", "5738", "5739", "V427"),
    "diabetes_without_complication": ("2500", "2501", "2502", "2503"),
    "diabetes_with_complication": ("2504", "2505", "2506", "2507"),
    "hemiplegia_or_paraplegia": ("3341", "342", "343", "3440", "3441", "3442", "3443", "3444", "3445", "3446", "3449"),
    "renal_disease": ("40301", "40311", "40391", "40402", "40403", "40412", "40413", "40492", "40493", "582")
    + tuple(f"583{digit}" for digit in range(0, 8))
    + ("585", "586", "V420", "V451", "V56"),
    "malignancy": expand_numeric_range(140, 172) + expand_numeric_range(174, 195) + expand_numeric_range(200, 208),
    "moderate_or_severe_liver_disease": ("4560", "4561", "4562", "5722", "5723", "5724", "5728"),
    "metastatic_solid_tumor": expand_numeric_range(196, 199),
    "hiv_aids": expand_numeric_range(42, 44, width=3),
}

ICD10_PREFIXES = {
    "myocardial_infarction": ("I21", "I22", "I252"),
    "congestive_heart_failure": ("I099", "I110", "I130", "I132", "I255", "I420", "I425", "I426", "I427", "I428", "I429", "I43", "I50", "P290"),
    "peripheral_vascular_disease": ("I70", "I71", "I72", "I73", "I77", "K551", "K558", "K559", "Z958", "Z959"),
    "cerebrovascular_disease": ("G45", "G46", "H340") + expand_alphanumeric_range("I60", "I69"),
    "dementia": ("F00", "F01", "F02", "F03", "F051", "G30", "G311"),
    "chronic_pulmonary_disease": ("I278", "I279") + expand_alphanumeric_range("J40", "J47") + expand_alphanumeric_range("J60", "J67") + ("J684", "J701", "J703"),
    "rheumatic_disease": ("M05", "M06", "M315", "M32", "M33", "M34", "M351", "M353", "M360"),
    "peptic_ulcer_disease": expand_alphanumeric_range("K25", "K28"),
    "mild_liver_disease": ("B18", "K700", "K701", "K702", "K703", "K709", "K713", "K714", "K717", "K73", "K74", "K760", "K762", "K763", "K764", "K768", "K769", "Z944"),
    "diabetes_without_complication": (
        "E100",
        "E101",
        "E106",
        "E108",
        "E109",
        "E110",
        "E111",
        "E116",
        "E118",
        "E119",
        "E120",
        "E121",
        "E126",
        "E128",
        "E129",
        "E130",
        "E131",
        "E136",
        "E138",
        "E139",
        "E140",
        "E141",
        "E146",
        "E148",
        "E149",
    ),
    "diabetes_with_complication": (
        "E102",
        "E103",
        "E104",
        "E105",
        "E107",
        "E112",
        "E113",
        "E114",
        "E115",
        "E117",
        "E122",
        "E123",
        "E124",
        "E125",
        "E127",
        "E132",
        "E133",
        "E134",
        "E135",
        "E137",
        "E142",
        "E143",
        "E144",
        "E145",
        "E147",
    ),
    "hemiplegia_or_paraplegia": ("G041", "G114", "G801", "G802", "G81", "G82", "G830", "G831", "G832", "G833", "G834", "G839"),
    "renal_disease": ("I120", "I131", "N032", "N033", "N034", "N035", "N036", "N037", "N052", "N053", "N054", "N055", "N056", "N057", "N18", "N19", "Z49", "Z940", "Z992"),
    "malignancy": expand_alphanumeric_range("C00", "C26") + expand_alphanumeric_range("C30", "C34") + expand_alphanumeric_range("C37", "C41") + ("C43",) + expand_alphanumeric_range("C45", "C58") + expand_alphanumeric_range("C60", "C76") + expand_alphanumeric_range("C81", "C85") + ("C88",) + expand_alphanumeric_range("C90", "C97"),
    "moderate_or_severe_liver_disease": ("I85", "I864", "I982", "K704", "K711", "K721", "K729", "K765", "K766", "K767"),
    "metastatic_solid_tumor": expand_alphanumeric_range("C77", "C80"),
    "hiv_aids": expand_alphanumeric_range("B20", "B24"),
}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="Create structured MIMIC-IV features for one admission per row.")
    parser.add_argument(
        "--cohort-path",
        type=Path,
        default=DEFAULT_COHORT_PATH,
        help="Admission-level cohort file used to define the target hadm_id set.",
    )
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
        help="Destination CSV for the structured feature table.",
    )
    parser.add_argument(
        "--diagnosis-chunksize",
        type=int,
        default=250_000,
        help="Chunk size for diagnoses_icd.",
    )
    parser.add_argument(
        "--lab-chunksize",
        type=int,
        default=1_000_000,
        help="Chunk size for labevents.",
    )
    parser.add_argument(
        "--prescription-chunksize",
        type=int,
        default=500_000,
        help="Chunk size for prescriptions.",
    )
    return parser.parse_args()


def load_cohort(file_path: Path) -> pd.DataFrame:
    """Load the cohort admissions that define the feature output rows."""

    cohort = pd.read_csv(file_path, usecols=["subject_id", "hadm_id"])
    cohort = cohort.drop_duplicates(subset=["hadm_id"]).copy()
    return cohort


def load_patients(file_path: Path) -> pd.DataFrame:
    """Load patient demographics used for age and gender features."""

    return pd.read_csv(file_path, usecols=PATIENT_COLUMNS)


def load_admissions(file_path: Path) -> pd.DataFrame:
    """Load admissions and derive prior-admission counts."""

    admissions = pd.read_csv(
        file_path,
        usecols=ADMISSION_COLUMNS,
        parse_dates=["admittime", "dischtime"],
    )
    admissions = admissions.sort_values(by=["subject_id", "admittime", "hadm_id"], kind="mergesort").copy()
    admissions["prior_admission_count"] = admissions.groupby("subject_id", sort=False).cumcount()
    admissions["length_of_stay"] = (admissions["dischtime"] - admissions["admittime"]).dt.total_seconds() / 86_400
    return admissions


def build_base_feature_frame(cohort: pd.DataFrame, admissions: pd.DataFrame, patients: pd.DataFrame) -> pd.DataFrame:
    """Create the cohort-aligned feature frame before large-table aggregates are added."""

    features = cohort.merge(admissions, on=["subject_id", "hadm_id"], how="left")
    features = features.merge(patients, on="subject_id", how="left")

    admission_year = features["admittime"].dt.year
    features["age"] = features["anchor_age"] + (admission_year - features["anchor_year"])

    features = features[
        [
            "subject_id",
            "hadm_id",
            "age",
            "gender",
            "length_of_stay",
            "admission_type",
            "prior_admission_count",
        ]
    ].copy()

    return features


def compute_icu_feature(icustays_path: Path, cohort_hadm_ids: set[int]) -> pd.DataFrame:
    """Create an ICU stay flag for each admission in the cohort."""

    icu_hadm_ids = pd.read_csv(icustays_path, usecols=ICUSTAY_COLUMNS)["hadm_id"].dropna().astype("int64").unique()
    icu_series = pd.Series(np.isin(sorted(cohort_hadm_ids), icu_hadm_ids).astype("int8"), index=sorted(cohort_hadm_ids))
    return icu_series.rename_axis("hadm_id").reset_index(name="icu_stay_flag")


def load_lab_item_map(d_labitems_path: Path) -> tuple[dict[int, str], list[str]]:
    """Resolve the selected blood lab item IDs from the lab dictionary."""

    labitems = pd.read_csv(d_labitems_path, usecols=DLABITEM_COLUMNS)
    itemid_to_feature: dict[int, str] = {}
    selected_features: list[str] = []

    for feature_name, definition in LAB_DEFINITIONS.items():
        matched = labitems[
            labitems["label"].isin(definition["labels"])
            & labitems["fluid"].isin(definition["fluid"])
            & labitems["category"].isin(definition["categories"])
        ].copy()

        if matched.empty:
            msg = f"No lab item IDs found for feature '{feature_name}'."
            raise ValueError(msg)

        for itemid in matched["itemid"].astype(int).tolist():
            itemid_to_feature[itemid] = feature_name
        selected_features.append(feature_name)

    return itemid_to_feature, selected_features


def startswith_any(series: pd.Series, prefixes: tuple[str, ...]) -> pd.Series:
    """Return a boolean series showing which codes start with any given prefix."""

    return series.str.startswith(prefixes)


def compute_charlson_chunk_flags(chunk: pd.DataFrame) -> pd.DataFrame:
    """Compute Charlson component flags for a filtered diagnosis chunk."""

    codes = chunk["icd_code"].fillna("").astype(str).str.upper().str.replace(".", "", regex=False)
    is_icd9 = chunk["icd_version"].eq(9)
    is_icd10 = chunk["icd_version"].eq(10)

    flag_data = {"hadm_id": chunk["hadm_id"].astype("int64").to_numpy()}

    for condition_name in CHARLSON_WEIGHTS:
        icd9_match = is_icd9 & startswith_any(codes, ICD9_PREFIXES[condition_name])
        icd10_match = is_icd10 & startswith_any(codes, ICD10_PREFIXES[condition_name])
        flag_data[condition_name] = (icd9_match | icd10_match).astype("int8").to_numpy()

    flag_df = pd.DataFrame(flag_data)
    return flag_df.groupby("hadm_id", sort=False)[list(CHARLSON_WEIGHTS)].max().astype("int8")


def compute_charlson_features(
    diagnoses_path: Path,
    cohort_hadm_ids: set[int],
    chunksize: int,
    logger,
) -> pd.DataFrame:
    """Compute Charlson Comorbidity Index scores from diagnoses_icd."""

    cohort_index = pd.Index(sorted(cohort_hadm_ids), name="hadm_id")
    charlson_flags = pd.DataFrame(0, index=cohort_index, columns=list(CHARLSON_WEIGHTS), dtype="int8")

    reader = pd.read_csv(diagnoses_path, usecols=DIAGNOSIS_COLUMNS, chunksize=chunksize)
    for chunk_index, chunk in enumerate(reader, start=1):
        filtered = chunk[chunk["hadm_id"].isin(cohort_hadm_ids)].copy()
        if filtered.empty:
            continue

        grouped_flags = compute_charlson_chunk_flags(filtered)
        current_values = charlson_flags.loc[grouped_flags.index]
        updated_values = np.maximum(current_values.to_numpy(dtype="int8"), grouped_flags.to_numpy(dtype="int8"))
        charlson_flags.loc[grouped_flags.index, list(CHARLSON_WEIGHTS)] = updated_values

        if chunk_index % 10 == 0:
            logger.info("Processed %s diagnosis chunks for Charlson features.", chunk_index)

    charlson_flags["diabetes_without_complication"] = (
        charlson_flags["diabetes_without_complication"] & (1 - charlson_flags["diabetes_with_complication"])
    ).astype("int8")
    charlson_flags["mild_liver_disease"] = (
        charlson_flags["mild_liver_disease"] & (1 - charlson_flags["moderate_or_severe_liver_disease"])
    ).astype("int8")
    charlson_flags["malignancy"] = (
        charlson_flags["malignancy"] & (1 - charlson_flags["metastatic_solid_tumor"])
    ).astype("int8")

    weighted_score = sum(charlson_flags[column] * weight for column, weight in CHARLSON_WEIGHTS.items())
    return weighted_score.rename("charlson_comorbidity_index").reset_index()


def update_lab_min_max(current: pd.DataFrame, incoming: pd.DataFrame, feature_name: str) -> None:
    """Update running min and max lab aggregates for a selected feature."""

    min_column = f"{feature_name}_min"
    max_column = f"{feature_name}_max"

    current_min = current.loc[incoming.index, min_column]
    current_max = current.loc[incoming.index, max_column]

    updated_min = current_min.where(current_min.notna(), incoming["min"])
    updated_min = np.minimum(updated_min, incoming["min"])

    updated_max = current_max.where(current_max.notna(), incoming["max"])
    updated_max = np.maximum(updated_max, incoming["max"])

    current.loc[incoming.index, min_column] = updated_min
    current.loc[incoming.index, max_column] = updated_max


def compute_lab_features(
    labevents_path: Path,
    cohort_hadm_ids: set[int],
    itemid_to_feature: dict[int, str],
    selected_features: list[str],
    chunksize: int,
    logger,
) -> pd.DataFrame:
    """Compute abnormal-lab counts and min/max lab aggregates for the cohort."""

    cohort_index = pd.Index(sorted(cohort_hadm_ids), name="hadm_id")
    abnormal_counts = pd.Series(0, index=cohort_index, dtype="int32", name="abnormal_lab_count")

    lab_columns: list[str] = []
    for feature_name in selected_features:
        lab_columns.extend((f"{feature_name}_min", f"{feature_name}_max"))
    lab_aggregates = pd.DataFrame(index=cohort_index, columns=lab_columns, dtype="float64")

    selected_itemids = set(itemid_to_feature)
    reader = pd.read_csv(labevents_path, usecols=LAB_COLUMNS, chunksize=chunksize)

    for chunk_index, chunk in enumerate(reader, start=1):
        filtered = chunk[chunk["hadm_id"].isin(cohort_hadm_ids)].copy()
        if filtered.empty:
            continue

        abnormal_mask = filtered["flag"].fillna("").astype(str).str.strip().str.lower().eq("abnormal")
        if abnormal_mask.any():
            abnormal_chunk = filtered.loc[abnormal_mask].groupby("hadm_id", sort=False).size()
            abnormal_counts.loc[abnormal_chunk.index.astype("int64")] += abnormal_chunk.astype("int32")

        selected_chunk = filtered[filtered["itemid"].isin(selected_itemids) & filtered["valuenum"].notna()].copy()
        if not selected_chunk.empty:
            selected_chunk["feature_name"] = selected_chunk["itemid"].map(itemid_to_feature)
            grouped = (
                selected_chunk.groupby(["hadm_id", "feature_name"], sort=False)["valuenum"]
                .agg(["min", "max"])
                .reset_index()
            )

            for feature_name in selected_features:
                feature_group = grouped[grouped["feature_name"] == feature_name]
                if feature_group.empty:
                    continue
                incoming = feature_group.set_index("hadm_id")[["min", "max"]]
                update_lab_min_max(lab_aggregates, incoming, feature_name)

        if chunk_index % 5 == 0:
            logger.info("Processed %s lab chunks for structured features.", chunk_index)

    return abnormal_counts.reset_index().merge(lab_aggregates.reset_index(), on="hadm_id", how="left")


def compute_prescription_counts(
    prescriptions_path: Path,
    cohort_hadm_ids: set[int],
    chunksize: int,
    logger,
) -> pd.DataFrame:
    """Count prescriptions per admission for the cohort."""

    prescription_counts = pd.Series(0, index=pd.Index(sorted(cohort_hadm_ids), name="hadm_id"), dtype="int32")
    reader = pd.read_csv(prescriptions_path, usecols=PRESCRIPTION_COLUMNS, chunksize=chunksize)

    for chunk_index, chunk in enumerate(reader, start=1):
        filtered = chunk[chunk["hadm_id"].isin(cohort_hadm_ids)]
        if not filtered.empty:
            chunk_counts = filtered.groupby("hadm_id", sort=False).size()
            prescription_counts.loc[chunk_counts.index.astype("int64")] += chunk_counts.astype("int32")

        if chunk_index % 10 == 0:
            logger.info("Processed %s prescription chunks for structured features.", chunk_index)

    return prescription_counts.rename("prescription_count").reset_index()


def fill_missing_values(features: pd.DataFrame) -> pd.DataFrame:
    """Impute missing values with cohort-safe defaults."""

    filled = features.copy()

    for column in ("gender", "admission_type"):
        filled[column] = filled[column].fillna("UNKNOWN")

    zero_fill_columns = [
        "prior_admission_count",
        "icu_stay_flag",
        "charlson_comorbidity_index",
        "abnormal_lab_count",
        "prescription_count",
    ]
    for column in zero_fill_columns:
        filled[column] = filled[column].fillna(0)

    median_fill_columns = ["age", "length_of_stay"] + [
        column
        for column in filled.columns
        if column.endswith("_min") or column.endswith("_max")
    ]
    for column in median_fill_columns:
        median_value = filled[column].median()
        fill_value = 0 if pd.isna(median_value) else median_value
        filled[column] = filled[column].fillna(fill_value)

    filled["length_of_stay"] = filled["length_of_stay"].round(2)

    integer_columns = [
        "hadm_id",
        "subject_id",
        "age",
        "prior_admission_count",
        "icu_stay_flag",
        "charlson_comorbidity_index",
        "abnormal_lab_count",
        "prescription_count",
    ]
    for column in integer_columns:
        filled[column] = filled[column].round().astype("int64")

    return filled


def main() -> None:
    """Generate the structured feature table."""

    ensure_project_dirs()
    args = parse_args()
    logger = setup_logging(name="structured_features", log_file="structured_features.log")

    if not args.cohort_path.exists():
        msg = f"Cohort file not found: {args.cohort_path}"
        raise FileNotFoundError(msg)
    if args.mimic_iv_dir is None:
        msg = "Could not find a default MIMIC-IV directory."
        raise FileNotFoundError(msg)

    patients_path = resolve_csv_path(args.mimic_iv_dir, PATIENTS_RELATIVE_PATH)
    admissions_path = resolve_csv_path(args.mimic_iv_dir, ADMISSIONS_RELATIVE_PATH)
    diagnoses_path = resolve_csv_path(args.mimic_iv_dir, DIAGNOSES_RELATIVE_PATH)
    labevents_path = resolve_csv_path(args.mimic_iv_dir, LABEVENTS_RELATIVE_PATH)
    prescriptions_path = resolve_csv_path(args.mimic_iv_dir, PRESCRIPTIONS_RELATIVE_PATH)
    icustays_path = resolve_csv_path(args.mimic_iv_dir, ICUSTAYS_RELATIVE_PATH)
    d_labitems_path = resolve_csv_path(args.mimic_iv_dir, DLABITEMS_RELATIVE_PATH)

    required_paths = {
        "patients": patients_path,
        "admissions": admissions_path,
        "diagnoses_icd": diagnoses_path,
        "labevents": labevents_path,
        "prescriptions": prescriptions_path,
        "icustays": icustays_path,
        "d_labitems": d_labitems_path,
    }
    missing = [name for name, path in required_paths.items() if path is None]
    if missing:
        msg = f"Missing required MIMIC-IV files: {', '.join(missing)}"
        raise FileNotFoundError(msg)

    logger.info("Loading cohort admissions from %s", args.cohort_path)
    cohort = load_cohort(args.cohort_path)
    cohort_hadm_ids = set(cohort["hadm_id"].astype("int64").tolist())
    logger.info("Cohort contains %s admissions", f"{len(cohort_hadm_ids):,}")

    logger.info("Loading patients and admissions")
    patients = load_patients(patients_path)
    admissions = load_admissions(admissions_path)
    features = build_base_feature_frame(cohort, admissions, patients)

    logger.info("Computing ICU stay feature")
    icu_features = compute_icu_feature(icustays_path, cohort_hadm_ids)
    features = features.merge(icu_features, on="hadm_id", how="left")

    logger.info("Computing Charlson comorbidity index")
    charlson_features = compute_charlson_features(
        diagnoses_path=diagnoses_path,
        cohort_hadm_ids=cohort_hadm_ids,
        chunksize=args.diagnosis_chunksize,
        logger=logger,
    )
    features = features.merge(charlson_features, on="hadm_id", how="left")

    logger.info("Resolving selected lab item IDs")
    itemid_to_feature, selected_features = load_lab_item_map(d_labitems_path)

    logger.info("Computing lab-based features")
    lab_features = compute_lab_features(
        labevents_path=labevents_path,
        cohort_hadm_ids=cohort_hadm_ids,
        itemid_to_feature=itemid_to_feature,
        selected_features=selected_features,
        chunksize=args.lab_chunksize,
        logger=logger,
    )
    features = features.merge(lab_features, on="hadm_id", how="left")

    logger.info("Computing prescription counts")
    prescription_features = compute_prescription_counts(
        prescriptions_path=prescriptions_path,
        cohort_hadm_ids=cohort_hadm_ids,
        chunksize=args.prescription_chunksize,
        logger=logger,
    )
    features = features.merge(prescription_features, on="hadm_id", how="left")

    features = fill_missing_values(features)
    features = features.sort_values(by=["subject_id", "hadm_id"], kind="mergesort").reset_index(drop=True)

    if not features["hadm_id"].is_unique:
        msg = "Structured feature table contains duplicate hadm_id values."
        raise ValueError(msg)

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(args.output_path, index=False)

    logger.info("Saved %s structured feature rows to %s", f"{len(features):,}", args.output_path)
    print(f"structured features shape: {features.shape}")
    print(f"structured features saved to: {args.output_path}")


if __name__ == "__main__":
    main()
