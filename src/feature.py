from common import *
import logging

# Input
INVENTORY_PATH = get_path("ingestion") / "inventory.csv"
print(INVENTORY_PATH)

# Output
DATASET_MANIFEST_PATH  = MANIFESTS / "dataset.csv"
EXCLODED_RECORED_PATH  = REPORTS / "excloded_recordes.csv"
DATASET_SUMMARY_PATH   = REPORTS / "dataset_summary.json"


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = {"path", "class_name", "class_id", "plant_type", "plant_id", "disease", "is_valid"}


def load_inventory() -> pd.DataFrame:
    """Load and validate the ingestion inventory schema."""
        
    gate(
        INVENTORY_PATH.is_file(),
        f"Inventory not found: {INVENTORY_PATH}. "
        "Run the ingestion stage first."
    )

    dataframe = pd.read_csv(INVENTORY_PATH)
    
    gate(not dataframe.empty, "The ingestion inventory is empty.")

    missing_columns = REQUIRED_COLUMNS - set(dataframe.columns)

    gate(
        not missing_columns,
        "Inventory is missing required columns: "
        f"{sorted(missing_columns)}. "
        f"Available columns: {list(dataframe.columns)}"
    )

    logger.info("Loaded %d inventory records.", len(dataframe))

    return dataframe


# ============================================================
# RECORD FILTERING
# ============================================================

def prepare_dataset(
dataframe: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Separate usable image records from excluded records.

    A record is retained only if:
      1. Ingestion marked it valid.
      2. Its metadata is consistent.
      3. Its image file exists.
      4. Its extension is supported.
    """

    dataframe = dataframe.copy()

    dataframe["file_exists"] = dataframe["path"].map(
        lambda value:  Path(value).is_file() if isinstance(value, str) else False
    )

    dataframe["extension"] = dataframe["path"].map(
        lambda value: Path(value).suffix.lower() if isinstance(value, str) else ""
    )

    dataframe["extension_supported"] = (
        dataframe["extension"].isin(IMAGE_EXTENSIONS)
    )

    # Build an explicit exclusion reason for auditing.
    reasons = []

    for row in dataframe.itertuples(index=False):
        row_reasons = []

        if not row.is_valid:
            row_reasons.append("failed_ingestion_validation")

        if not row.file_exists:
            row_reasons.append("file_not_found")

        if not row.extension_supported:
            row_reasons.append("unsupported_extension")

        reasons.append(";".join(row_reasons))

    dataframe["exclusion_reason"] = reasons

    valid_mask = (
        dataframe["is_valid"].eq(True)
        & dataframe["file_exists"]
        & dataframe["extension_supported"]
    )

    clean_dataframe = dataframe.loc[valid_mask].copy()
    excluded_dataframe = dataframe.loc[~valid_mask].copy()

    # Keep the useful metadata for downstream processing.
    manifest_columns = ["path", "class_name", "class_id", "plant_id", "plant_type", "disease"]

    # Preserve additional ingestion metadata when available.
    optional_columns = ["width", "height", "format", "file_size_bytes", "source", "ingested_at"]

    manifest_columns += [
        column for column in optional_columns if column in clean_dataframe.columns
    ]

    clean_dataframe = clean_dataframe[manifest_columns].copy()

    return (
        clean_dataframe.reset_index(drop=True),
        excluded_dataframe.reset_index(drop=True),
    )


# ============================================================
# DATASET VALIDATION
# ============================================================

def validate_prepared_dataset(dataframe: pd.DataFrame) -> None:
    """Check that the prepared dataset is usable."""

    gate(
        not dataframe.empty,
        "Dataset preparation produced zero valid images. "
        "Inspect the excluded records report."
    )

    gate(
        (duplicate_count:=int(dataframe["path"].duplicated().sum())) == 0,
        f"Found {duplicate_count} duplicate image paths "
        "in the prepared manifest."
    )

    gate(
        dataframe["class_name"].nunique() >= 2,
        "The prepared dataset must contain at least "
        "two classes."
    )

    gate(
        not dataframe[["path", "class_name", "plant_type", "disease"]].isna().any().any(),
        "The prepared dataset contains missing required metadata."
    )

    # Every image must exist at the time of validation.
    missing_paths = [
        path for path in dataframe["path"] if not Path(path).is_file()
    ]

    
    gate(
        len(missing_paths) == 0,
        f"{len(missing_paths)} image files disappeared "
        "during dataset preparation."
    )

    logger.info("Prepared dataset validation passed.")

# ============================================================
# OUTPUT GENERATION
# ============================================================

def save_dataset_manifest(dataframe: pd.DataFrame) -> None:
    """Save the clean dataset manifest."""
    dataframe.to_csv(DATASET_MANIFEST_PATH, index=False)


def save_excluded_records(dataframe: pd.DataFrame) -> None:
    """Save excluded records and their reasons."""

    if dataframe.empty:
        logger.info("No records were excluded.")
        return

    dataframe.to_csv(EXCLUDED_RECORDS_PATH,
        index=False,
    )

    logger.info(
        "Saved excluded records: %s",
        EXCLUDED_RECORDS_PATH,
    )


def save_dataset_summary(clean_dataframe: pd.DataFrame, original_count: int, excluded_count: int) -> None:
    """Save dataset preparation statistics."""

    summary = {
        "input_images": original_count,
        "accepted_images": len(clean_dataframe),
        "excluded_images": excluded_count,
        "class_count": int(clean_dataframe["class_name"].nunique()),
        "plant_count": int(clean_dataframe["plant_type"].nunique()),
        "class_distribution": {
            str(label): int(count)
            for label, count in (
                clean_dataframe["class_name"].value_counts().sort_index().items()
            )
        },
        "plant_distribution": {
            str(label): int(count)
            for label, count in (
                clean_dataframe["plant_type"].value_counts().sort_index().items()
            )
        },
    }

    with DATASET_SUMMARY_PATH.open("w", encoding="utf-8") as file:
        json.dump(summary,file,indent=4,ensure_ascii=False)

    logger.info("Saved dataset summary: %s", DATASET_SUMMARY_PATH)


# ============================================================
# PIPELINE ENTRY POINT
# ============================================================

def run_dataset_preparation() -> None:
    """Execute dataset preparation."""

    logger.info("Starting dataset preparation.")
    inventory = load_inventory()

    clean_dataframe, excluded_dataframe = prepare_dataset(inventory)

    validate_prepared_dataset(clean_dataframe)
    save_dataset_manifest(clean_dataframe)
    save_excluded_records(excluded_dataframe)
    save_dataset_summary(clean_dataframe=clean_dataframe,original_count=len(inventory),excluded_count=len(excluded_dataframe))

    logger.info(
        "Dataset preparation completed: %d accepted, %d excluded.",len(clean_dataframe),len(excluded_dataframe),
    )


if __name__ == "__main__":
    run_dataset_preparation()