"""Cleaning steps. Each function does one documented job so the pipeline can be read and reused.

No scaling or normalisation is applied: the brief asks for variables to stay on their
original clinical scale during EDA.
"""

import numpy as np
import pandas as pd

NUMERIC_COLS = [
    "Age",
    "BMI",
    "Waist_Circumference_cm",
    "Sleep_Hours",
    "Creatinine_mg_dL",
    "Fasting_Glucose_mg_dL",
    "Cholesterol_mg_dL",
]

# Ordered categories (lowest exposure first) so charts and codes follow clinical order.
ORDINAL_LEVELS = {
    "Salt_Intake": ["Low", "Normal", "High", "Very High"],
    "Physical_Activity": ["Active", "Moderate", "Light", "Sedentary"],
    "Alcohol_Consumption": ["None", "Occasional", "Moderate", "Heavy"],
    "Stress_Level": ["Low", "Moderate", "High", "Very High"],
    "Smoking_Status": ["Never", "Former", "Current"],
}
BINARY_COLS = ["Family_History_HTN", "Hypertension"]


def tidy_text(df: pd.DataFrame) -> pd.DataFrame:
    """Strip stray spaces and standardise capitalisation in text columns."""
    out = df.copy()
    for col in out.select_dtypes(include=["object", "string"]).columns:
        out[col] = out[col].str.strip().str.title().replace({"Very high": "Very High"})
    # Title-casing would turn "Stage 1 Hypertension" etc. unchanged; Yes/No stay Yes/No.
    return out


def remove_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop exact duplicate rows. Returns the cleaned frame and how many were removed."""
    n_before = len(df)
    out = df.drop_duplicates().reset_index(drop=True)
    return out, n_before - len(out)


def recode_alcohol_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Treat blank alcohol entries as 'None' (non-drinker).

    The source has no 'None' level, 27% of rows are blank, and the blank group's
    hypertension rate sits below 'Occasional' - consistent with non-drinkers whose
    field was left empty. A flag keeps the original state visible.
    """
    out = df.copy()
    out["Alcohol_Was_Blank"] = out["Alcohol_Consumption"].isna()
    out["Alcohol_Consumption"] = out["Alcohol_Consumption"].fillna("None")
    return out


def add_age_band(df: pd.DataFrame) -> pd.DataFrame:
    """Five clinically familiar age bands (used for grouping and group-wise imputation)."""
    out = df.copy()
    out["Age_Group"] = pd.cut(
        out["Age"],
        bins=[17, 29, 44, 59, 74, 120],
        labels=["18-29", "30-44", "45-59", "60-74", "75+"],
    )
    return out


def impute_numeric_by_group(
    df: pd.DataFrame, columns: list[str], group_cols: tuple[str, ...] = ("Gender", "Age_Group")
) -> pd.DataFrame:
    """Fill numeric gaps with the median of patients of the same sex and age band.

    Waist, creatinine, glucose and cholesterol all differ by sex and rise with age,
    so a single overall median would pull values towards the wrong group. The median
    is used rather than the mean because glucose and creatinine are right-skewed.
    """
    out = df.copy()
    for col in columns:
        group_median = out.groupby(list(group_cols), observed=True)[col].transform("median")
        out[col] = out[col].fillna(group_median).fillna(out[col].median())
    return out


def impute_categorical_mode(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Fill small categorical gaps (under 2%) with the most common level."""
    out = df.copy()
    for col in columns:
        out[col] = out[col].fillna(out[col].mode().iloc[0])
    return out


def encode(df: pd.DataFrame) -> pd.DataFrame:
    """Ordered categoricals for display, integer codes for correlation, 0/1 for Yes/No.

    Ordinal variables get codes 0..k in exposure order (e.g. Salt Low=0 .. Very High=3).
    Smoking is kept as a nominal category and one-hot encoded only where a model needs it,
    because 'Former' is not simply between 'Never' and 'Current' in risk terms.
    """
    out = df.copy()
    for col, levels in ORDINAL_LEVELS.items():
        out[col] = pd.Categorical(out[col], categories=levels, ordered=True)
        if col != "Smoking_Status":
            out[f"{col}_Code"] = out[col].cat.codes
    for col in BINARY_COLS:
        out[f"{col}_Flag"] = (out[col] == "Yes").astype(int)
    out["Male"] = (out["Gender"] == "Male").astype(int)
    return out


def clean_pipeline(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Run every cleaning step in order and return the data plus a log of what changed."""
    log = {"rows_in": len(raw), "missing_before": raw.isna().sum()[lambda s: s > 0].to_dict()}

    df = tidy_text(raw)
    df, log["duplicates_removed"] = remove_duplicates(df)
    df = recode_alcohol_missing(df)
    df = add_age_band(df)
    df = impute_numeric_by_group(df, [c for c in NUMERIC_COLS if df[c].isna().any()])
    df = impute_categorical_mode(df, ["Salt_Intake", "Stress_Level"])
    df = encode(df)

    log["rows_out"] = len(df)
    log["missing_after"] = int(df.drop(columns=["Alcohol_Was_Blank"]).isna().sum().sum())
    return df, log


def check_label_rule(df: pd.DataFrame) -> pd.Series:
    """Test how exactly the Hypertension label is reproduced by BP thresholds."""
    s, d = df["Systolic_BP_mmHg"], df["Diastolic_BP_mmHg"]
    yes = df["Hypertension"] == "Yes"
    acc_cat = np.select(
        [(s >= 140) | (d >= 90), (s >= 130) | (d >= 80), (s >= 120) & (d < 80)],
        ["Stage 2 Hypertension", "Stage 1 Hypertension", "Elevated"],
        default="Normal",
    )
    return pd.Series(
        {
            "Label = SBP>=130 or DBP>=80 (ACC/AHA 2017)": ((s >= 130) | (d >= 80)).eq(yes).mean(),
            "Label = SBP>=140 or DBP>=90 (NICE clinic)": ((s >= 140) | (d >= 90)).eq(yes).mean(),
            "BP_Category = ACC/AHA categories": (acc_cat == df["BP_Category"]).mean(),
        },
        name="share_of_rows_matching",
    )
