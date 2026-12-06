from common import *
import logging
from collections import defaultdict
from PIL import Image, ImageOps 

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

    dataframe.to_csv(EXCLUDED_RECORDS_PATH, index=False)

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
# EXACT DUPLICATE DETECTION
# ============================================================

def calculate_sha256(path: Path) -> str:
    """Calculate the SHA-256 hash of a file."""

    sha256 = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


# ============================================================
# PERCEPTUAL HASHING
# ============================================================

def calculate_phash(path: Path) -> tuple[str, int]:
    """
    Calculate perceptual hash.

    Returns:
        Hash as a hexadecimal string.
        Hash as an integer for efficient Hamming distance.
    """

    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        phash = imagehash.phash(image)

    hash_string = str(phash)
    hash_integer = int(hash_string, 16)

    return hash_string, hash_integer


def hamming_distance(hash1: int, hash2: int) -> int:
    """Calculate the Hamming distance between two hashes."""
    return (hash1 ^ hash2).bit_count()


##############################################################
# ============================================================
# BK-TREE
# ============================================================

class BKTree:
    """
    Burkhard-Keller tree for efficient similarity searches
    using Hamming distance.
    """

    def __init__(self):
        self.root = None

    def add(self, value: int, item: dict) -> None:
        """Insert a perceptual hash into the tree."""

        node = (value, item, {})

        if self.root is None:
            self.root = node
            return

        current = self.root

        while True:
            distance = hamming_distance(value, current[0])

            if distance in current[2]:
                current = current[2][distance]
            else:
                current[2][distance] = node
                break

    def search(self, value: int, threshold: int) -> list:
        """Find hashes within the specified Hamming distance."""

        if self.root is None:
            return []

        results = []
        stack = [self.root]

        while stack:
            current = stack.pop()

            distance = hamming_distance(value, current[0])

            if distance <= threshold:
                results.append((distance, current[1]))

            lower = distance - threshold
            upper = distance + threshold

            for edge, child in current[2].items():
                if lower <= edge <= upper:
                    stack.append(child)

        return results


# ============================================================
# UNION-FIND
# ============================================================

class UnionFind:
    """Manage connected duplicate groups."""

    def __init__(self):
        self.parent = {}
        self.rank = {}

    def add(self, item):
        if item not in self.parent:
            self.parent[item] = item
            self.rank[item] = 0

    def find(self, item):
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])

        return self.parent[item]

    def union(self, item1, item2):
        root1 = self.find(item1)
        root2 = self.find(item2)

        if root1 == root2:
            return

        if self.rank[root1] < self.rank[root2]:
            root1, root2 = root2, root1

        self.parent[root2] = root1

        if self.rank[root1] == self.rank[root2]:
            self.rank[root1] += 1

    def get_groups(self):
        groups = defaultdict(list)

        for item in self.parent:
            groups[self.find(item)].append(item)

        return groups


# ============================================================
# DUPLICATE DETECTION
# ============================================================

def detect_duplicates(scan: dict, phash_threshold: int = 4) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Detect exact and near-duplicate images and assign groups.

    All images are preserved, including duplicates.

    Args:
        scan: Dictionary mapping class names to image paths.
        phash_threshold: Maximum Hamming distance for near duplicates.

    Returns:
        image_groups: Image inventory with duplicate group IDs.
        duplicate_pairs: Detected duplicate relationships.
        errors: Images that could not be processed.
    """

    records = []
    duplicate_pairs = []
    errors = []

    sha256_index = {}
    phash_tree = BKTree()
    union_find = UnionFind()

    seen_paths = set()

    # --------------------------------------------------------
    # PROCESS IMAGES
    # --------------------------------------------------------

    total_images = sum(len(paths) for paths in scan.values())

    logger.info("Starting duplicate detection: %d images", total_images)

    for class_name, paths in scan.items():
        for image_path in paths:

            path = Path(image_path)
            path_string = str(image_path)

            if path_string in seen_paths:
                logger.warning("Repeated image path: %s", path_string)
                continue

            seen_paths.add(path_string)
            try:
                sha256 = calculate_sha256(path)
                phash_string, phash_integer = calculate_phash(path)

            except (OSError, ValueError) as error:
                errors.append({"path": path_string,"class_name": class_name,"error": str(error)})
                continue

            record = {
                "path": path_string,
                "class_name": class_name,
                "sha256": sha256,
                "phash": phash_string,
                "phash_integer": phash_integer,
            }

            records.append(record)
            union_find.add(path_string)

            # EXACT DUPLICATE DETECTION
            if sha256 in sha256_index:
                original = sha256_index[sha256]
                union_find.union(path_string,original["path"])

                duplicate_pairs.append({
                    "image_1": original["path"],
                    "image_2": path_string,
                    "duplicate_type": "exact",
                    "hamming_distance": 0,
                    "same_class": (
                        original["class_name"] == class_name
                    ),
                })

            else:
                sha256_index[sha256] = record

            # NEAR-DUPLICATE DETECTION
            candidates = phash_tree.search(phash_integer,phash_threshold)
            for distance, candidate in candidates:

                # Exact duplicates have already been recorded.
                if candidate["sha256"] == sha256:
                    continue

                union_find.union(path_string,candidate["path"])

                duplicate_pairs.append({
                    "image_1": candidate["path"],
                    "image_2": path_string,
                    "duplicate_type": "near",
                    "hamming_distance": distance,
                    "same_class": (
                        candidate["class_name"] == class_name
                    ),
                })

            phash_tree.add(phash_integer, record)


    # GROUP GENERATION
    groups = union_find.get_groups()

    # Deterministic group ordering.
    ordered_groups = sorted(groups.values(),key=lambda members: min(members))
    group_mapping = {}

    for index, members in enumerate(ordered_groups, start=1):
        group_id = f"group_{index:06d}"
        for path in members:
            group_mapping[path] = group_id

    image_groups = pd.DataFrame(records)
    image_groups["duplicate_group_id"] = (image_groups["path"].map(group_mapping))

    group_sizes = image_groups.groupby("duplicate_group_id")["path"].transform("size")

    image_groups["group_size"] = group_sizes
    image_groups["is_duplicate"] = group_sizes > 1

    image_groups = image_groups.drop(columns=["phash_integer"])
    duplicate_pairs_df = pd.DataFrame(
        duplicate_pairs,
        columns=["image_1","image_2","duplicate_type","hamming_distance","same_class"]
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    summary = {
        "total_images": total_images,
        "processed_images": len(records),
        "failed_images": len(errors),
        "unique_sha256_hashes": len(sha256_index),
        "exact_duplicate_pairs": sum(
            pair["duplicate_type"] == "exact" for pair in duplicate_pairs
        ),
        "near_duplicate_pairs": sum(
            pair["duplicate_type"] == "near" for pair in duplicate_pairs
        ),
        "duplicate_groups": sum(
            len(members) > 1 for members in groups.values()
        ),
        "singleton_groups": sum(
            len(members) == 1 for members in groups.values()
        ),
        "total_groups": len(groups),
        "phash_threshold": phash_threshold,
    }

    logger.info("Duplicate detection completed.")
    logger.info("Summary: %s", summary)

    return image_groups, duplicate_pairs_df, {"summary": summary,"errors": errors}


# ============================================================
# OUTPUT GENERATION
# ============================================================

def save_duplicate_results(
    image_groups: pd.DataFrame,
    duplicate_pairs: pd.DataFrame,
    results: dict,
    artifacts_dir: Path,
    reports_dir: Path,
) -> None:
    """Save duplicate grouping results and diagnostic reports."""

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    image_groups.to_csv(
        artifacts_dir / "image_groups.csv", index=False
    )

    duplicate_pairs.to_csv(
        reports_dir / "duplicate_pairs.csv", index=False
    )

    with (reports_dir / "duplicate_summary.json").open("w", encoding="utf-8") as file:
        json.dump(results["summary"],file,indent=4,ensure_ascii=False)

    pd.DataFrame(results["errors"]).to_csv(reports_dir / "duplicate_processing_errors.csv",index=False)
    logger.info("Duplicate results saved.")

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


    scan = defaultdict(list)

    for row in prepared_df.itertuples(index=False):
        scan[row.class_name].append(str(row.path))

    scan = dict(scan)

    gate(len(scan) >= 2, "Duplicate detection requires at least two classes.")

    image_groups, duplicate_pairs, duplicate_results = detect_duplicates(scan=scan,phash_threshold=4)

    prepared_df["path"] = prepared_df["path"].astype(str)
    image_groups["path"] = image_groups["path"].astype(str)

    prepared_df = prepared_df.merge(
        image_groups[["path", "duplicate_group_id"]],on="path",how="left",validate="one_to_one"
    )

    gate(
        prepared_df["duplicate_group_id"].notna().all(),
        "Some dataset images were not assigned a duplicate group."
    )

    save_dataset_manifest(prepared_df)
    save_excluded_records(excluded_df)
    save_dataset_summary(prepared_df)

    save_duplicate_results(
        image_groups=image_groups,
        duplicate_pairs=duplicate_pairs,
        results=duplicate_results,
        artifacts_dir=Path("artifacts/duplicate_groups"),
        reports_dir=Path("reports/feature_engineering"),
    )

    logger.info(
        "Dataset preparation completed successfully. "
        "Images: %d | Classes: %d | Duplicate groups: %d",
        len(prepared_df),
        prepared_df["class_name"].nunique(),
        image_groups["duplicate_group_id"].nunique(),
    )

    # logger.info(
    #     "Dataset preparation completed: %d accepted, %d excluded.",len(clean_dataframe),len(excluded_dataframe),
    # )


if __name__ == "__main__":
    run_dataset_preparation()