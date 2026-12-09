"""Clinically meaningful derived variables.

Thresholds follow widely used guidance so that clinicians recognise the groups:
WHO BMI classes, NICE/IDF waist thresholds, ADA glucose bands, NCEP cholesterol bands,
CKD-EPI 2021 eGFR with KDIGO stages.
"""

import numpy as np
import pandas as pd


def bmi_category(df: pd.DataFrame) -> pd.Series:
    return pd.cut(
        df["BMI"],
        bins=[0, 18.5, 25, 30, 35, 100],
        labels=["Underweight", "Healthy", "Overweight", "Obese I", "Obese II+"],
        right=False,
    )


def central_obesity(df: pd.DataFrame) -> pd.Series:
    """Waist risk using sex-specific cut-offs (men 94/102 cm, women 80/88 cm)."""
    w, male = df["Waist_Circumference_cm"], df["Gender"] == "Male"
    high = np.where(male, w >= 102, w >= 88)
    raised = np.where(male, w >= 94, w >= 80)
    labels = np.select([high, raised], ["High", "Increased"], default="Low")
    return pd.Categorical(labels, categories=["Low", "Increased", "High"], ordered=True)


def glucose_category(df: pd.DataFrame) -> pd.Series:
    return pd.cut(
        df["Fasting_Glucose_mg_dL"],
        bins=[0, 100, 126, 1000],
        labels=["Normal (<100)", "Impaired (100-125)", "Diabetic range (126+)"],
        right=False,
    )


def cholesterol_category(df: pd.DataFrame) -> pd.Series:
    return pd.cut(
        df["Cholesterol_mg_dL"],
        bins=[0, 200, 240, 1000],
        labels=["Desirable (<200)", "Borderline (200-239)", "High (240+)"],
        right=False,
    )


def sleep_category(df: pd.DataFrame) -> pd.Series:
    return pd.cut(
        df["Sleep_Hours"],
        bins=[0, 6, 9.01, 24],
        labels=["Short (<6h)", "Recommended (6-9h)", "Long (>9h)"],
        right=False,
    )


def egfr_ckd_epi_2021(df: pd.DataFrame) -> pd.Series:
    """Estimated GFR (mL/min/1.73m2) from creatinine, age and sex; race-free 2021 equation."""
    scr = df["Creatinine_mg_dL"]
    female = df["Gender"] == "Female"
    kappa = np.where(female, 0.7, 0.9)
    alpha = np.where(female, -0.241, -0.302)
    ratio = scr / kappa
    egfr = (
        142
        * np.minimum(ratio, 1) ** alpha
        * np.maximum(ratio, 1) ** -1.200
        * 0.9938 ** df["Age"]
        * np.where(female, 1.012, 1.0)
    )
    return pd.Series(egfr, index=df.index).round(1)


def kidney_stage(egfr: pd.Series) -> pd.Series:
    return pd.cut(
        egfr,
        bins=[0, 60, 90, 1000],
        labels=["Reduced (<60)", "Mildly reduced (60-89)", "Normal (90+)"],
        right=False,
    )


def lifestyle_risk_score(df: pd.DataFrame) -> pd.Series:
    """Count of modifiable risk behaviours present (0-6).

    High/very high salt, sedentary activity, heavy alcohol, current smoking,
    high/very high stress, short sleep (<6h). A simple, explainable tally - not a
    validated clinical score.
    """
    flags = pd.DataFrame(
        {
            "salt": df["Salt_Intake"].isin(["High", "Very High"]),
            "inactive": df["Physical_Activity"] == "Sedentary",
            "alcohol": df["Alcohol_Consumption"] == "Heavy",
            "smoker": df["Smoking_Status"] == "Current",
            "stress": df["Stress_Level"].isin(["High", "Very High"]),
            "short_sleep": df["Sleep_Hours"] < 6,
        }
    )
    return flags.sum(axis=1)


def metabolic_risk_count(df: pd.DataFrame) -> pd.Series:
    """Count of metabolic markers present (0-4): obesity, high waist, glucose >=100, cholesterol >=240."""
    flags = pd.DataFrame(
        {
            "obese": df["BMI"] >= 30,
            "waist": df["Central_Obesity"] == "High",
            "glucose": df["Fasting_Glucose_mg_dL"] >= 100,
            "chol": df["Cholesterol_mg_dL"] >= 240,
        }
    )
    return flags.sum(axis=1)


def bp_descriptors(df: pd.DataFrame) -> pd.DataFrame:
    """BP-derived measures. These come from the same readings that define the label,
    so they describe hypertensive patients; they are NOT used as risk factors."""
    s, d = df["Systolic_BP_mmHg"], df["Diastolic_BP_mmHg"]
    return pd.DataFrame(
        {
            "Pulse_Pressure": s - d,
            "Mean_Arterial_Pressure": (s + 2 * d) / 3,
            "HTN_NICE_140_90": ((s >= 140) | (d >= 90)).map({True: "Yes", False: "No"}),
        },
        index=df.index,
    ).round(1)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Attach every engineered variable to a cleaned dataframe."""
    out = df.copy()
    out["BMI_Category"] = bmi_category(out)
    out["Central_Obesity"] = central_obesity(out)
    out["Glucose_Category"] = glucose_category(out)
    out["Cholesterol_Category"] = cholesterol_category(out)
    out["Sleep_Category"] = sleep_category(out)
    out["eGFR"] = egfr_ckd_epi_2021(out)
    out["Kidney_Function"] = kidney_stage(out["eGFR"])
    out["Lifestyle_Risk_Score"] = lifestyle_risk_score(out)
    out["Metabolic_Risk_Count"] = metabolic_risk_count(out)
    out = pd.concat([out, bp_descriptors(out)], axis=1)
    return out
