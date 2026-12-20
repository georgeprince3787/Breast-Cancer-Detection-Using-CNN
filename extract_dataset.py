import tarfile
from pathlib import Path

BASE_DIR = Path(__file__).parent
DATASET_DIR = BASE_DIR / "dataset"

TAR_FILE = DATASET_DIR / "BreaKHis_v1.tar.gz"

if not TAR_FILE.exists():
    raise FileNotFoundError(f"Archive not found: {TAR_FILE}")

print("Extracting BreakHis dataset...")

with tarfile.open(TAR_FILE, "r:gz") as tar:
    tar.extractall(DATASET_DIR)

print("Extraction completed!")