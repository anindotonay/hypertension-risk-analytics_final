"""Loading the raw dataset and producing a data-quality profile."""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "hypertension_dataset_5000.xlsx"
CLEAN_DATA_PATH = PROJECT_ROOT / "data" / "hypertension_clean.csv"

# Columns that restate the outcome. Hypertension is defined from Systolic/Diastolic BP,
# and BP_Category is the same thresholds expressed as four levels.
TARGET = "Hypertension"
BP_COLUMNS = ["Systolic_BP_mmHg", "Diastolic_BP_mmHg", "BP_Category"]


def load_raw(path: Path | str = RAW_DATA_PATH) -> pd.DataFrame:
    """Read the raw Excel file exactly as supplied."""
    return pd.read_excel(path)


def profile(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: type, missing count/percent, unique values and an example."""
    return pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "n_missing": df.isna().sum(),
            "pct_missing": (df.isna().mean() * 100).round(1),
            "n_unique": df.nunique(),
            "example": df.apply(lambda s: s.dropna().iloc[0] if s.notna().any() else None),
        }
    )


def category_levels(df: pd.DataFrame) -> dict:
    """Value counts (including missing) for every text column, to spot inconsistent labels."""
    text_cols = df.select_dtypes(include=["object", "string"]).columns
    return {c: df[c].value_counts(dropna=False).to_dict() for c in text_cols}


def iqr_outliers(df: pd.DataFrame, columns: list[str], k: float = 1.5) -> pd.DataFrame:
    """Count values outside Q1 - k*IQR and Q3 + k*IQR for each numeric column."""
    rows = []
    for col in columns:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - k * iqr, q3 + k * iqr
        rows.append(
            {
                "variable": col,
                "lower_fence": round(low, 2),
                "upper_fence": round(high, 2),
                "n_below": int((df[col] < low).sum()),
                "n_above": int((df[col] > high).sum()),
                "min": df[col].min(),
                "max": df[col].max(),
            }
        )
    return pd.DataFrame(rows).set_index("variable")
