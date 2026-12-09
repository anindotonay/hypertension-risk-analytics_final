"""Hypertension Risk Patterns - an educational decision-support tool for clinical staff.

Run from the project root:  streamlit run app/streamlit_app.py
The app re-uses the notebook's pipeline in src/, so both always show the same numbers.
It describes group-level patterns only and never scores or diagnoses an individual patient.
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis import rate_table, stratified_rates  # noqa: E402
from src.data_loader import load_raw  # noqa: E402
from src.features import add_features  # noqa: E402
from src.preprocessing import clean_pipeline  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, GREY = "#257de0", "#f47230", "#00b894", "#f2a600", "#8a8a8a"
SERIES = [BLUE, ORANGE, AQUA, YELLOW, "#ee7fac"]
MIN_GROUP = 30  # groups smaller than this are flagged as unreliable

# Friendly names for clinical users -> column in the data
FACTORS = {
    "Age group": "Age_Group",
    "Sex": "Gender",
    "Family history of hypertension": "Family_History_HTN",
    "Salt intake": "Salt_Intake",
    "Physical activity": "Physical_Activity",
    "Alcohol": "Alcohol_Consumption",
    "Smoking": "Smoking_Status",
    "Stress level": "Stress_Level",
    "Sleep": "Sleep_Category",
    "BMI class": "BMI_Category",
    "Waist risk (sex-specific)": "Central_Obesity",
    "Fasting glucose": "Glucose_Category",
    "Cholesterol": "Cholesterol_Category",
    "Kidney function (eGFR)": "Kidney_Function",
    "Number of lifestyle risks (0-5+)": "Lifestyle_Risks",
    "Number of metabolic risks (0-4)": "Metabolic_Risk_Count",
}
MARKERS = {
    "Age (years)": "Age",
    "BMI": "BMI",
    "Waist (cm)": "Waist_Circumference_cm",
    "Fasting glucose (mg/dL)": "Fasting_Glucose_mg_dL",
    "Cholesterol (mg/dL)": "Cholesterol_mg_dL",
    "eGFR (mL/min/1.73m²)": "eGFR",
    "Sleep (hours)": "Sleep_Hours",
}

st.set_page_config(page_title="Hypertension Risk Patterns", page_icon="🩺", layout="wide")


# ----------------------------------------------------------------------------- data
@st.cache_data
def load_data() -> tuple[pd.DataFrame, dict]:
    clean, log = clean_pipeline(load_raw())
    df = add_features(clean)
    df["HTN_NICE_Flag"] = (df["HTN_NICE_140_90"] == "Yes").astype(int)
    # Very few patients have 5 or 6 lifestyle risks (36 and 1), so they are grouped as "5+"
    capped = df["Lifestyle_Risk_Score"].clip(upper=5).map(lambda v: "5+" if v == 5 else str(v))
    df["Lifestyle_Risks"] = pd.Categorical(capped, categories=["0", "1", "2", "3", "4", "5+"], ordered=True)
    return df, log


df_all, clean_log = load_data()


# ----------------------------------------------------------------------------- helpers
def outcome_column(definition: str) -> str:
    return "Hypertension_Flag" if definition.startswith("130/80") else "HTN_NICE_Flag"


def prevalence_chart(table: pd.DataFrame, title: str, baseline: float, baseline_label: str = "all selected patients") -> go.Figure:
    t = table.reset_index()
    t.columns = ["group"] + list(t.columns[1:])
    t["group"] = t["group"].astype(str)
    t["colour"] = [BLUE if n >= MIN_GROUP else GREY for n in t["n"]]
    fig = go.Figure(
        go.Bar(
            x=t["group"],
            y=t["rate_%"],
            marker_color=t["colour"],
            error_y=dict(
                type="data", symmetric=False,
                array=t["ci_high_%"] - t["rate_%"], arrayminus=t["rate_%"] - t["ci_low_%"],
                color="#444", thickness=1.2, width=4,
            ),
            text=[f"{r:.0f}%" for r in t["rate_%"]],
            textposition="inside", insidetextanchor="start", textfont=dict(color="white"),
            customdata=t[["n", "cases", "ci_low_%", "ci_high_%"]],
            hovertemplate="<b>%{x}</b><br>Prevalence %{y:.1f}% (95% CI %{customdata[2]:.1f}–%{customdata[3]:.1f})"
                          "<br>%{customdata[1]} of %{customdata[0]} patients<extra></extra>",
        )
    )
    fig.add_hline(y=baseline, line_dash="dash", line_color=GREY,
                  annotation_text=f"{baseline_label} {baseline:.0f}%", annotation_position="top left")
    fig.update_layout(title=title, yaxis_title="Hypertension prevalence (%)", yaxis_range=[0, 100],
                      xaxis_title=None, height=420, margin=dict(t=60, b=40), plot_bgcolor="white", xaxis_type="category")
    fig.update_yaxes(gridcolor="#eeeeee")
    return fig


def grouped_chart(pivot: pd.DataFrame, counts: pd.DataFrame, title: str, legend_title: str) -> go.Figure:
    fig = go.Figure()
    for i, col in enumerate(pivot.columns):
        fig.add_bar(
            x=[str(x) for x in pivot.index], y=pivot[col], name=str(col),
            marker_color=SERIES[i % len(SERIES)],
            customdata=counts[col].values,
            hovertemplate=f"<b>{legend_title}: {col}</b><br>%{{x}}: %{{y:.1f}}%<br>n = %{{customdata}}<extra></extra>",
        )
    fig.update_layout(barmode="group", title=title, yaxis_title="Hypertension prevalence (%)", yaxis_range=[0, 100],
                      legend_title=legend_title, height=420, plot_bgcolor="white", xaxis_type="category", bargap=0.25, bargroupgap=0.05,
                      margin=dict(t=60, b=40))
    fig.update_yaxes(gridcolor="#eeeeee")
    return fig


def small_group_note(table: pd.DataFrame) -> None:
    small = table[table["n"] < MIN_GROUP]
    if len(small):
        st.caption(f"⚠️ Grey bars / groups with fewer than {MIN_GROUP} patients "
                   f"({', '.join(map(str, small.index))}) are too small to rely on.")


# ----------------------------------------------------------------------------- sidebar
st.sidebar.title("🩺 Hypertension Risk Patterns")
page = st.sidebar.radio("Section", ["1 · Data Overview", "2 · Explore Risk Factors", "3 · Key Findings"])

st.sidebar.markdown("### Hypertension definition")
definition = st.sidebar.radio(
    "Count a patient as hypertensive when BP is at least…",
    ["130/80 (ACC/AHA - dataset label)", "140/90 (NICE - UK practice)"],
    help="The dataset's Yes/No label uses the US 130/80 threshold. UK clinics diagnose at 140/90 (NICE NG136).",
)
OUT = outcome_column(definition)

st.sidebar.markdown("### Focus on a patient group")
age_range = st.sidebar.slider("Age range", 18, 90, (18, 90))
sexes = st.sidebar.multiselect("Sex", ["Female", "Male"], default=["Female", "Male"])
fam = st.sidebar.multiselect("Family history", ["No", "Yes"], default=["No", "Yes"])

df = df_all[
    df_all["Age"].between(*age_range) & df_all["Gender"].isin(sexes) & df_all["Family_History_HTN"].isin(fam)
]
st.sidebar.metric("Patients selected", f"{len(df):,} of {len(df_all):,}")
st.sidebar.caption("Filters apply to the Explore section. The Overview and Key Findings describe the whole clinic population.")

st.info(
    "**Educational tool, not a diagnostic or prediction tool.** It shows patterns across groups of patients in "
    "this clinic's anonymised data. It does not assess any individual patient — clinical judgement and BP "
    "measurement remain the basis for diagnosis.",
    icon="ℹ️",
)

if len(df) == 0 and page.startswith("2"):
    st.warning("No patients match these filters. Widen the age range or select at least one sex and family-history option.")
    st.stop()


# ============================================================================= PAGE 1
if page.startswith("1"):
    st.title("Data Overview: what is our patient population like?")
    d = df_all
    acc = d["Hypertension_Flag"].mean() * 100
    nice = d["HTN_NICE_Flag"].mean() * 100

    c = st.columns(5)
    c[0].metric("Patients", f"{len(d):,}")
    c[1].metric("Hypertension (130/80 label)", f"{acc:.1f}%")
    c[1].caption(f"{int(d['Hypertension_Flag'].sum()):,} patients")
    c[2].metric("Hypertension (NICE 140/90)", f"{nice:.1f}%")
    c[2].caption(f"{int(d['HTN_NICE_Flag'].sum()):,} patients")
    c[3].metric("Age range", f"{d['Age'].min():.0f}–{d['Age'].max():.0f}")
    c[3].caption(f"median {d['Age'].median():.0f} years")
    c[4].metric("Female / male", f"{(d['Gender'].eq('Female').mean()*100):.0f}% / {(d['Gender'].eq('Male').mean()*100):.0f}%")

    st.subheader("How hypertension is defined in this data")
    left, right = st.columns([3, 2])
    with left:
        cat_order = ["Normal", "Elevated", "Stage 1 Hypertension", "Stage 2 Hypertension"]
        counts = d["BP_Category"].value_counts().reindex(cat_order)
        fig = go.Figure(go.Bar(
            x=counts.index, y=counts.values, marker_color=[BLUE, BLUE, ORANGE, ORANGE],
            text=[f"{v:,}<br>({v/len(d)*100:.0f}%)" for v in counts.values], textposition="outside",
            hovertemplate="%{x}: %{y:,} patients<extra></extra>",
        ))
        fig.update_layout(title="Patients by BP category (orange = labelled hypertensive)", height=360,
                          yaxis_title="Patients", plot_bgcolor="white", margin=dict(t=50), yaxis_range=[0, 3200])
        fig.update_yaxes(gridcolor="#eeeeee")
        st.plotly_chart(fig, width="stretch")
    with right:
        st.markdown(
            """
            The dataset labels a patient hypertensive when **systolic ≥ 130 or diastolic ≥ 80 mmHg**
            (US ACC/AHA 2017). This matches the label for **every** patient.

            UK practice (NICE NG136) diagnoses at **140/90**. Under that rule, the **1,147 "Stage 1" patients**
            would not be hypertensive, and prevalence drops from **35% to 12%**.

            Because BP *defines* the label, BP readings are **not** shown as risk factors in this tool.
            Use the sidebar to switch between the two definitions.
            """
        )

    st.subheader("Population profile")
    t1, t2, t3 = st.tabs(["Demographics", "Lifestyle", "Clinical markers"])
    with t1:
        a, b = st.columns(2)
        fig = px.histogram(d, x="Age", color="Hypertension", nbins=36, barmode="stack",
                           color_discrete_map={"No": BLUE, "Yes": ORANGE}, category_orders={"Hypertension": ["No", "Yes"]})
        fig.update_layout(title="Age distribution", height=340, plot_bgcolor="white", bargap=0.05, yaxis_title="Patients")
        a.plotly_chart(fig, width="stretch")
        b.plotly_chart(prevalence_chart(rate_table(d, "Gender"), "Prevalence by sex", acc, "all patients").update_layout(height=340),
                       width="stretch")
    with t2:
        # Levels listed from lowest to highest-risk exposure; darker = higher risk
        lifestyle = {
            "Salt": ("Salt_Intake", ["Low", "Normal", "High", "Very High"]),
            "Activity": ("Physical_Activity", ["Active", "Moderate", "Light", "Sedentary"]),
            "Alcohol": ("Alcohol_Consumption", ["None", "Occasional", "Moderate", "Heavy"]),
            "Smoking": ("Smoking_Status", ["Never", "Former", "Current"]),
            "Stress": ("Stress_Level", ["Low", "Moderate", "High", "Very High"]),
            "Sleep": ("Sleep_Category", ["Long (>9h)", "Recommended (6-9h)", "Short (<6h)"]),
        }
        ramp = ["#cce3fd", "#84b9f3", "#2370cd", "#0e3d7e"]
        fig = go.Figure()
        for name, (col, levels) in lifestyle.items():
            share = d[col].astype(str).value_counts(normalize=True) * 100
            colours = ramp if len(levels) == 4 else [ramp[0], ramp[2], ramp[3]]
            for lvl, colour in zip(levels, colours):
                pct = share.get(lvl, 0)
                fig.add_bar(y=[name], x=[pct], orientation="h", marker_color=colour,
                            marker_line_color="white", marker_line_width=2, showlegend=False,
                            text=f"{lvl.split(' (')[0]} {pct:.0f}%", textposition="inside", insidetextanchor="middle",
                            textfont=dict(color="#191919" if colour in ramp[:2] else "white"),
                            hovertemplate=f"{name}: {lvl} — {pct:.1f}% of patients<extra></extra>")
        fig.update_layout(barmode="stack", height=380, plot_bgcolor="white", xaxis_title="% of patients",
                          title="How patients split across each lifestyle factor (darker = higher-risk level)",
                          uniformtext=dict(minsize=9, mode="hide"),
                          yaxis=dict(categoryorder="array", categoryarray=list(lifestyle)[::-1]))
        st.plotly_chart(fig, width="stretch")
        st.caption("Alcohol 'None' includes the 27% of records where alcohol was left blank (see data notes below).")
    with t3:
        summary = d[list(MARKERS.values())].describe(percentiles=[0.25, 0.5, 0.75]).T[["mean", "25%", "50%", "75%", "min", "max"]]
        summary.index = list(MARKERS.keys())
        st.dataframe(summary.round(1), width="stretch")
        flags = pd.DataFrame({
            "Marker": ["BMI ≥ 30 (obese)", "High-risk waist", "Fasting glucose 100–125", "Fasting glucose ≥ 126",
                       "Cholesterol ≥ 240", "eGFR < 60"],
            "Patients": [(d["BMI"] >= 30).sum(), (d["Central_Obesity"] == "High").sum(),
                         d["Fasting_Glucose_mg_dL"].between(100, 125.99).sum(), (d["Fasting_Glucose_mg_dL"] >= 126).sum(),
                         (d["Cholesterol_mg_dL"] >= 240).sum(), (d["eGFR"] < 60).sum()],
        })
        flags["% of clinic"] = (flags["Patients"] / len(d) * 100).round(1)
        st.dataframe(flags, hide_index=True, width="stretch")

    with st.expander("📋 Data quality and how the data was prepared — read before interpreting"):
        st.markdown(
            f"""
            | What we found | What we did | Why it matters for you |
            |---|---|---|
            | No duplicate records | Nothing removed | All {clean_log['rows_out']:,} patients are included |
            | Alcohol blank for 1,368 patients (27%), and no "None" option | Treated blanks as **non-drinkers** | Their hypertension rate (29%) is the lowest of any alcohol group. If some actually drink, alcohol effects are slightly understated |
            | 1–4% missing for waist, glucose, cholesterol, creatinine, sleep, salt, stress | Filled with the typical value for the same sex and age group | Results were checked on complete records only — conclusions are unchanged |
            | Extreme but plausible values (e.g. glucose 173, BMI 43.5) | **Kept** | These are real high-risk patients |
            | BP readings and BP category define the Yes/No label | Not used as risk factors | Otherwise BP would appear to "explain" hypertension — a circular result |
            | Creatinine depends on sex and muscle mass | Converted to **eGFR** (CKD-EPI 2021) | Matches how kidney function is read in practice |
            """
        )


# ============================================================================= PAGE 2
elif page.startswith("2"):
    st.title("Explore Risk Factors")
    st.caption(f"Showing **{len(df):,} patients** · definition: **{definition}** · use the sidebar to focus on a group.")
    base = df[OUT].mean() * 100

    tab_a, tab_b, tab_c = st.tabs(["One factor", "Two factors together", "Clinical markers"])

    with tab_a:
        factor_name = st.selectbox("Choose a risk factor", list(FACTORS), index=3)
        col = FACTORS[factor_name]
        table = rate_table(df, col, outcome=OUT)
        st.plotly_chart(prevalence_chart(table, f"Hypertension prevalence by {factor_name.lower()}", base), width="stretch")
        small_group_note(table)
        reliable = table[table["n"] >= MIN_GROUP]
        if len(reliable) >= 2:
            hi, lo = reliable["rate_%"].idxmax(), reliable["rate_%"].idxmin()
            st.markdown(
                f"**Reading this chart:** prevalence ranges from **{reliable.loc[lo, 'rate_%']:.0f}%** ({lo}) "
                f"to **{reliable.loc[hi, 'rate_%']:.0f}%** ({hi}) — a {reliable.loc[hi, 'rate_%'] - reliable.loc[lo, 'rate_%']:.0f}-point "
                f"difference. Whiskers show the 95% confidence interval; where whiskers overlap a lot, the difference "
                f"may be due to chance."
            )
        if col == "Smoking_Status":
            st.warning("Former smokers are much older than current smokers, so their higher raw rate mostly reflects age. "
                       "Narrow the age range in the sidebar to compare like with like.")
        if col == "Sleep_Category":
            st.warning("Short sleep is linked to stress. Once stress and age are taken into account, sleep is no longer "
                       "independently associated with hypertension in this data.")
        if col == "Kidney_Function":
            st.warning("eGFR falls with age, and hypertension can itself damage the kidneys, so this pattern does not show "
                       "which comes first.")
        with st.expander("See the numbers"):
            st.dataframe(table.rename(columns={"n": "patients", "cases": "hypertensive", "rate_%": "prevalence %",
                                               "ci_low_%": "95% CI low", "ci_high_%": "95% CI high"}), width="stretch")

    with tab_b:
        a, b = st.columns(2)
        f1 = a.selectbox("Main factor (x-axis)", list(FACTORS), index=3, key="f1")
        options = [f for f in ["Sex", "Age group", "Family history of hypertension", "Physical activity", "BMI class"] if f != f1]
        f2 = b.selectbox("Split by", options, index=0, key="f2")
        c1, c2 = FACTORS[f1], FACTORS[f2]
        piv = stratified_rates(df, c1, c2, outcome=OUT)
        cnt = df.pivot_table(index=c1, columns=c2, values=OUT, aggfunc="size", observed=True).reindex_like(piv)
        st.plotly_chart(grouped_chart(piv, cnt, f"{f1} split by {f2.lower()}", f2), width="stretch")
        if (cnt < MIN_GROUP).any().any():
            st.caption(f"⚠️ Some combinations have fewer than {MIN_GROUP} patients — hover a bar to see its size.")
        st.markdown(
            "**Why look at two factors together?** A difference can disappear or reverse within subgroups "
            "(e.g. smoking split by age group). If the gap between bars stays similar across the x-axis, the two factors "
            "add independently; if it widens, they may compound each other (e.g. salt split by family history)."
        )

    with tab_c:
        m_name = st.selectbox("Choose a measurement", list(MARKERS), index=2)
        m = MARKERS[m_name]
        plot_df = df.assign(Status=df[OUT].map({0: "No hypertension", 1: "Hypertension"}))
        fig = px.box(plot_df, x="Status", y=m, color="Status", points=False,
                     category_orders={"Status": ["No hypertension", "Hypertension"]},
                     color_discrete_map={"No hypertension": BLUE, "Hypertension": ORANGE})
        fig.update_layout(title=f"{m_name}: patients with vs without hypertension", showlegend=False, height=420,
                          yaxis_title=m_name, xaxis_title=None, plot_bgcolor="white")
        fig.update_yaxes(gridcolor="#eeeeee")
        st.plotly_chart(fig, width="stretch")
        med = plot_df.groupby("Status")[m].median()
        if {"Hypertension", "No hypertension"} <= set(med.index):
            st.markdown(f"Median **{med['Hypertension']:.1f}** with hypertension vs **{med['No hypertension']:.1f}** without. "
                        "Boxes show the middle 50% of patients; overlapping boxes mean the marker alone cannot separate the groups.")


# ============================================================================= PAGE 3
else:
    st.title("Key Findings for clinical staff")
    st.caption("Whole clinic population (5,000 patients), dataset label (130/80). Each finding links to the evidence and its limits.")
    d = df_all
    base = d["Hypertension_Flag"].mean() * 100

    def finding(n, headline, practice, caveat, fig):
        st.markdown(f"### {n}. {headline}")
        left, right = st.columns([3, 2])
        left.plotly_chart(fig, width="stretch", key=f"finding_{n}")
        right.markdown(f"**What it means in practice**  \n{practice}")
        right.caption(f"**Caveat:** {caveat}")
        st.divider()

    finding(
        1, "Modifiable risks add up — about 10 points per behaviour",
        "Patients with none of the six behaviours (high salt, sedentary, heavy alcohol, smoking, high stress, short sleep) "
        "are 16% hypertensive; with three or more, at least half. Reducing even one behaviour is a realistic consultation goal.",
        "A simple count that weights each behaviour equally — not a validated clinical score.",
        prevalence_chart(rate_table(d, "Lifestyle_Risks"), "Prevalence by number of lifestyle risks", base, "all patients"),
    )
    piv = stratified_rates(d, "Salt_Intake", "Family_History_HTN")
    cnt = d.pivot_table(index="Salt_Intake", columns="Family_History_HTN", values="Hypertension_Flag", aggfunc="size", observed=True)
    finding(
        2, "Salt is the strongest modifiable factor — especially with a family history",
        "Very high salt: 54% vs 18% for low salt, and it remains the strongest lifestyle factor after accounting for age, sex, "
        "weight and other habits. With a family history as well, prevalence reaches 66%. These patients are the priority for salt advice.",
        "Salt intake is self-reported and likely under-estimated.",
        grouped_chart(piv, cnt, "Salt intake split by family history", "Family history"),
    )
    piv = stratified_rates(d[d["BMI_Category"] != "Underweight"], "BMI_Category", "Physical_Activity")
    cnt = d.pivot_table(index="BMI_Category", columns="Physical_Activity", values="Hypertension_Flag", aggfunc="size", observed=True).reindex_like(piv)
    finding(
        3, "Inactivity matters at every weight",
        "Sedentary patients are more often hypertensive in every BMI class (overweight: 46% vs 22% active). "
        "Activity advice is relevant for healthy-weight patients too.",
        "Activity is self-reported; the 'Obese II+ / Active' group is small (17 patients).",
        grouped_chart(piv, cnt, "BMI class split by physical activity", "Activity"),
    )
    piv = stratified_rates(d, "Age_Group", "Gender")
    cnt = d.pivot_table(index="Age_Group", columns="Gender", values="Hypertension_Flag", aggfunc="size", observed=True)
    finding(
        4, "Men are higher at every age, but women catch up after 60",
        "Men aged 30–44 are already at 30%, so screening shouldn't wait for middle age. Women's prevalence climbs "
        "steeply after 60 — older women should not be treated as low risk.",
        "A snapshot in time: age differences mix ageing with generational differences.",
        grouped_chart(piv, cnt, "Age group split by sex", "Sex"),
    )
    finding(
        5, "Impaired fasting glucose already signals high prevalence",
        "Half of patients with fasting glucose 100–125 mg/dL are hypertensive, though they are not in the diabetic range. "
        "A pre-diabetic result is a good prompt to check blood pressure. Waist (sex-specific) is more informative than BMI.",
        "Glucose and BP problems often develop together; this does not show which comes first.",
        prevalence_chart(rate_table(d, "Glucose_Category"), "Prevalence by fasting glucose", base, "all patients"),
    )
    piv = stratified_rates(d, "Age_Group", "Smoking_Status")
    cnt = d.pivot_table(index="Age_Group", columns="Smoking_Status", values="Hypertension_Flag", aggfunc="size", observed=True)
    finding(
        6, "Watch for misleading raw comparisons: smoking and age",
        "Former smokers look riskier than current smokers overall (43% vs 36%) only because they are older (median 58 vs 44). "
        "Within each age group, current smokers are highest under 60. Always compare like-for-like ages.",
        "Smoking history is self-reported; amount smoked is not recorded.",
        grouped_chart(piv, cnt, "Age group split by smoking status", "Smoking"),
    )

    st.markdown("### Limitations of this tool")
    st.markdown(
        """
        - **Associations, not causes.** The data is a single snapshot; it cannot show that changing a factor will lower BP.
        - **Definition.** The dataset uses 130/80; UK diagnosis uses 140/90 (switch in the sidebar on the Explore page).
        - **Missing information.** No medication data (treated patients may have lower BP), no diet detail, ethnicity or deprivation.
        - **Self-reported lifestyle.** Salt, alcohol and activity are likely under- or over-reported.
        - **One clinic.** Patterns may not hold for other populations.
        """
    )
