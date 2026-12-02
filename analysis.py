"""Statistical summaries used by both the notebook and the app."""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

OUTCOME = "Hypertension_Flag"


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson confidence interval for a proportion (stable for small groups)."""
    if n == 0:
        return (np.nan, np.nan)
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def rate_table(df: pd.DataFrame, group: str, outcome: str = OUTCOME) -> pd.DataFrame:
    """Hypertension prevalence per group with counts and 95% CI, in category order."""
    g = df.groupby(group, observed=True)[outcome].agg(n="size", cases="sum")
    g["rate_%"] = (g["cases"] / g["n"] * 100).round(1)
    ci = [wilson_ci(c, n) for c, n in zip(g["cases"], g["n"])]
    g["ci_low_%"] = [round(lo * 100, 1) for lo, _ in ci]
    g["ci_high_%"] = [round(hi * 100, 1) for _, hi in ci]
    return g


def chi_square(df: pd.DataFrame, group: str, outcome: str = OUTCOME) -> dict:
    """Chi-square test of independence plus Cramer's V as an effect size."""
    table = pd.crosstab(df[group], df[outcome])
    chi2, p, dof, _ = stats.chi2_contingency(table)
    v = np.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1)))
    return {"variable": group, "chi2": round(chi2, 1), "dof": dof, "p_value": p, "cramers_v": round(v, 3)}


def association_summary(df: pd.DataFrame, categorical: list[str]) -> pd.DataFrame:
    """Rank categorical variables by strength of association with hypertension."""
    rows = [chi_square(df, c) for c in categorical]
    out = pd.DataFrame(rows).set_index("variable").sort_values("cramers_v", ascending=False)
    out["p_value"] = out["p_value"].map(lambda p: "<0.001" if p < 0.001 else f"{p:.3f}")
    return out


def numeric_comparison(df: pd.DataFrame, columns: list[str], outcome: str = OUTCOME) -> pd.DataFrame:
    """Medians by outcome, Mann-Whitney p-value and rank-biserial effect size.

    Mann-Whitney is used because glucose, creatinine and BMI are skewed.
    Rank-biserial r: 0.1 small, 0.3 medium, 0.5 large.
    """
    rows = []
    for col in columns:
        yes = df.loc[df[outcome] == 1, col]
        no = df.loc[df[outcome] == 0, col]
        u, p = stats.mannwhitneyu(yes, no, alternative="two-sided")
        r = 2 * u / (len(yes) * len(no)) - 1
        rows.append(
            {
                "variable": col,
                "median_no_HTN": round(no.median(), 2),
                "median_HTN": round(yes.median(), 2),
                "difference": round(yes.median() - no.median(), 2),
                "p_value": "<0.001" if p < 0.001 else f"{p:.3f}",
                "rank_biserial_r": round(r, 3),
            }
        )
    return pd.DataFrame(rows).set_index("variable").sort_values("rank_biserial_r", ascending=False)


def stratified_rates(df: pd.DataFrame, rows: str, cols: str, outcome: str = OUTCOME) -> pd.DataFrame:
    """Prevalence (%) for every combination of two variables - used to check confounding."""
    return (df.pivot_table(index=rows, columns=cols, values=outcome, aggfunc="mean", observed=True) * 100).round(1)


def adjusted_odds_ratios(df: pd.DataFrame, formula: str) -> pd.DataFrame:
    """Logistic regression odds ratios with 95% CI.

    Used here to describe associations after accounting for other variables at the
    same time (e.g. is smoking still linked once age is considered?). It is an
    explanatory summary, not a prediction model for individual patients.
    """
    model = smf.logit(formula, data=df).fit(disp=False)
    ci = np.exp(model.conf_int())
    out = pd.DataFrame(
        {
            "odds_ratio": np.exp(model.params),
            "ci_low": ci[0],
            "ci_high": ci[1],
            "p_value": model.pvalues,
        }
    ).drop(index="Intercept")
    out["p_value"] = out["p_value"].map(lambda p: "<0.001" if p < 0.001 else f"{p:.3f}")
    return out.round(3), model


def rescale_odds_ratio(table: pd.DataFrame, term: str, step: float, new_name: str) -> pd.DataFrame:
    """Express a per-unit odds ratio per `step` units (e.g. per 10 years). A negative step
    flips direction (e.g. per 10 units LOWER eGFR), so the CI bounds swap."""
    out = table.copy()
    orr, lo, hi = (float(out.at[term, c]) for c in ["odds_ratio", "ci_low", "ci_high"])
    new = [orr**step, lo**step, hi**step]
    out.at[term, "odds_ratio"] = new[0]
    out.at[term, "ci_low"], out.at[term, "ci_high"] = min(new[1:]), max(new[1:])
    return out.rename(index={term: new_name})


def tidy_term(term: str) -> str:
    """Turn a patsy term such as 'C(Salt_Intake)[T.High]' into 'Salt_Intake: High'."""
    if term.startswith("C("):
        var = term[2 : term.index(")")].split(",")[0]
        level = term.split("[T.")[-1].rstrip("]")
        short = {"Salt_Intake": "Salt", "Physical_Activity": "Activity", "Alcohol_Consumption": "Alcohol",
                 "Smoking_Status": "Smoking", "Stress_Level": "Stress", "Family_History_HTN": "Family history",
                 "Gender": "Sex"}
        return f"{short.get(var, var)}: {level}"
    return term
