"""Download the Bengaluru House Price dataset via kagglehub into backend/data/."""

from pathlib import Path
import shutil
import kagglehub

DATASET_SLUG = "amitabhajoy/bengaluru-house-price-data"
TARGET_FILENAME = "Bengaluru_House_Data.csv"


def get_data_dir() -> Path:
    """Return the backend/data directory path."""
    return Path(__file__).resolve().parent.parent / "data"


def download_bengaluru_data(force: bool = False) -> Path:
    """Download Bengaluru_House_Data.csv using kagglehub if not already present.

    Args:
        force: If True, re-copy even if target file already exists.

    Returns:
        Path to the CSV file in backend/data/.
    """
    data_dir = get_data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)
    target_path = data_dir / TARGET_FILENAME

    if target_path.exists() and not force:
        print(f"Dataset already present at {target_path}; skipping download.")
        return target_path

    print(f"Downloading dataset '{DATASET_SLUG}' via kagglehub...")
    downloaded_dir = Path(kagglehub.dataset_download(DATASET_SLUG))
    source_path = downloaded_dir / TARGET_FILENAME
    if not source_path.exists():
        matches = list(downloaded_dir.rglob("*.csv"))
        if not matches:
            raise FileNotFoundError(
                f"No CSV file found in downloaded dataset directory: {downloaded_dir}"
            )
        source_path = matches[0]

    shutil.copy2(source_path, target_path)
    print(f"Copied dataset to {target_path}")
    return target_path


if __name__ == "__main__":
    download_bengaluru_data()
