"""Data inspection, cleaning, and preprocessing for Bengaluru House Price data."""

from pathlib import Path
import re
from typing import Any
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_CSV = DATA_DIR / "Bengaluru_House_Data.csv"
CLEAN_CSV = DATA_DIR / "clean_house_data.csv"

REQUIRED_COLUMNS = ["location", "size", "total_sqft", "bath", "price"]


def parse_bhk(size_val: Any) -> int | None:
    """Extract integer BHK count from strings like '2 BHK', '4 Bedroom', or '1 RK'."""
    if pd.isna(size_val):
        return None
    match = re.match(r"^\s*(\d+)\s*(?:BHK|Bedroom|RK)\b", str(size_val), re.IGNORECASE)
    if match:
        val = int(match.group(1))
        return val if val > 0 else None
    return None


def parse_sqft(sqft_val: Any) -> float | None:
    """Convert total_sqft to float; take midpoint for 'low - high' ranges, drop other units."""
    if pd.isna(sqft_val):
        return None
    text = str(sqft_val).strip()
    if "-" in text:
        parts = text.split("-")
        if len(parts) == 2:
            try:
                low = float(parts[0].strip())
                high = float(parts[1].strip())
                if low > 0 and high > 0:
                    return (low + high) / 2.0
            except ValueError:
                return None
        return None
    try:
        val = float(text)
        return val if val > 0 else None
    except ValueError:
        return None


def inspect_raw_data(df: pd.DataFrame) -> dict[str, Any]:
    """Return column names, dtypes, missing value counts, and duplicate row count."""
    return {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": {col: int(cnt) for col, cnt in df.isna().sum().items()},
        "duplicate_rows": int(df.duplicated().sum()),
    }


def clean_house_data(
    raw_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean raw Bengaluru house data and track rows removed at each step.

    Steps:
    1. Inspect raw data.
    2. Parse BHK from 'size' and total_sqft (midpoint for ranges, drop non-sqft units).
    3. Strip location whitespace and drop rows with missing core values.
    4. Remove exact duplicate rows.
    5. Remove properties with < 300 sqft per BHK.
    6. Remove properties with bath > bhk + 2 (and bath <= 0 or price <= 0).
    """
    inspection = inspect_raw_data(raw_df)
    steps: list[dict[str, Any]] = []
    df = raw_df.copy()
    initial_rows = len(df)

    # Normalize location whitespace early
    if "location" in df.columns:
        df["location"] = df["location"].apply(
            lambda x: str(x).strip() if pd.notna(x) else x
        )

    # Step 1: Parse BHK from size and total_sqft
    df["bhk"] = df["size"].apply(parse_bhk)
    df["total_sqft_num"] = df["total_sqft"].apply(parse_sqft)

    before = len(df)
    df = df.dropna(subset=["location", "bhk", "total_sqft_num", "bath", "price"]).copy()
    df = df[df["location"].astype(str).str.len() > 0].copy()
    removed_missing_or_units = before - len(df)
    steps.append(
        {
            "step": "Drop missing values & non-sqft units",
            "rows_before": before,
            "rows_removed": removed_missing_or_units,
            "rows_after": len(df),
        }
    )

    df["bhk"] = df["bhk"].astype(int)
    df["bath"] = pd.to_numeric(df["bath"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["total_sqft"] = df["total_sqft_num"].astype(float)
    df = df.drop(columns=["total_sqft_num"])

    before = len(df)
    df = df.dropna(subset=["bath", "price"]).copy()
    df = df[(df["bath"] > 0) & (df["price"] > 0)].copy()
    df["bath"] = df["bath"].astype(int)
    removed_invalid_nums = before - len(df)
    if removed_invalid_nums > 0:
        steps.append(
            {
                "step": "Drop non-positive/invalid bath or price",
                "rows_before": before,
                "rows_removed": removed_invalid_nums,
                "rows_after": len(df),
            }
        )

    # Step 2: Remove duplicates on core features + original columns
    before = len(df)
    df = df.drop_duplicates().copy()
    removed_dups = before - len(df)
    steps.append(
        {
            "step": "Remove duplicate rows",
            "rows_before": before,
            "rows_removed": removed_dups,
            "rows_after": len(df),
        }
    )

    # Step 3: Remove under 300 sq ft per BHK
    before = len(df)
    df = df[(df["total_sqft"] / df["bhk"]) >= 300.0].copy()
    removed_small_sqft = before - len(df)
    steps.append(
        {
            "step": "Remove < 300 sqft per BHK",
            "rows_before": before,
            "rows_removed": removed_small_sqft,
            "rows_after": len(df),
        }
    )

    # Step 4: Remove bathrooms > BHK + 2
    before = len(df)
    df = df[df["bath"] <= (df["bhk"] + 2)].copy()
    removed_bath_outliers = before - len(df)
    steps.append(
        {
            "step": "Remove bath > BHK + 2",
            "rows_before": before,
            "rows_removed": removed_bath_outliers,
            "rows_after": len(df),
        }
    )

    clean_cols = ["location", "total_sqft", "bath", "bhk", "price"]
    clean_df = df[clean_cols].reset_index(drop=True)

    summary = {
        "inspection": inspection,
        "initial_rows": initial_rows,
        "final_rows": len(clean_df),
        "total_removed": initial_rows - len(clean_df),
        "steps": steps,
    }
    return clean_df, summary


def run_data_pipeline(
    raw_path: Path = RAW_CSV,
    clean_path: Path = CLEAN_CSV,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load raw CSV, clean it, print a step-by-step report, and save clean_house_data.csv."""
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {raw_path}. Run download_data.py first."
        )

    raw_df = pd.read_csv(raw_path)
    clean_df, summary = clean_house_data(raw_df)

    clean_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(clean_path, index=False)

    print("=== Raw Dataset Inspection ===")
    print(f"Rows: {summary['inspection']['rows']}")
    print(f"Columns: {summary['inspection']['columns']}")
    print(f"Dtypes: {summary['inspection']['dtypes']}")
    print(f"Missing values: {summary['inspection']['missing_values']}")
    print(f"Duplicate rows (raw): {summary['inspection']['duplicate_rows']}")
    print("\n=== Cleaning Steps ===")
    for s in summary["steps"]:
        print(
            f"- {s['step']}: removed {s['rows_removed']} rows "
            f"({s['rows_before']} -> {s['rows_after']})"
        )
    print(f"\nSaved {len(clean_df)} clean rows to {clean_path}")
    return clean_df, summary


if __name__ == "__main__":
    run_data_pipeline()
