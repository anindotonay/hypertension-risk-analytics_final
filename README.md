# Hypertension Risk Analytics and Decision-Support Application

CMP7005 PRAC1 — analysis of anonymised data for 5,000 primary-care patients to understand what is associated with hypertension, plus a Streamlit app that helps GPs and practice nurses explore those patterns.

> **Not a diagnostic tool.** The app describes patterns across groups of patients. It does not assess or predict hypertension for any individual.

## Repository structure

```
hypertension-risk-analytics_final/
├── data/
│   ├── hypertension_dataset_5000.xlsx   # raw dataset as supplied
│   └── hypertension_clean.csv           # cleaned + engineered data (written by the notebook)
├── notebooks/
│   └── hypertension_eda.ipynb           # Tasks 1, 2a–2c, 3 summary, 4 conclusion
├── src/                                 # reusable modules shared by notebook and app
│   ├── data_loader.py                   # load raw data, data-quality profile, outlier check
│   ├── preprocessing.py                 # cleaning pipeline, encoding, BP-label check
│   ├── features.py                      # clinical feature engineering (eGFR, waist risk, risk counts…)
│   ├── analysis.py                      # prevalence + CIs, chi-square, Mann-Whitney, adjusted odds ratios
│   └── plotting.py                      # consistent matplotlib charts for the notebook
├── app/
│   └── streamlit_app.py                 # decision-support application
├── requirements.txt
└── README.md
```

## How to run

Requires Python 3.10 or newer and Git.

```
git clone https://github.com/anindotonay/hypertension-risk-analytics_final.git
cd hypertension-risk-analytics_final
pip install -r requirements.txt

# App (run from the project root)
streamlit run app/streamlit_app.py
```

The app opens at `http://localhost:8501`.

## Key decisions

- **Blood-pressure variables define the target.** `Hypertension` = systolic ≥ 130 or diastolic ≥ 80 (ACC/AHA 2017) for all 5,000 patients, and `BP_Category` uses the same thresholds. They are therefore not treated as risk factors. The app can also show the UK NICE 140/90 definition.
- **Alcohol blanks (27%) recoded as "None"** (no non-drinker option exists; blanks have the lowest prevalence).
- **Small gaps (1–4%) imputed** with sex × age-band medians (numeric) or mode (categorical). A complete-case sensitivity check gives the same conclusions.
- **No scaling or normalisation**, so all variables stay on their clinical scale.

## App sections

1. **Data Overview:** population summary, how hypertension is defined, lifestyle and clinical profile, data-quality notes.
2. **Explore Risk Factors:** filter by age, sex and family history; switch between 130/80 and 140/90 definitions; view prevalence by any factor with 95% CIs, two factors together, or clinical markers.
3. **Key Findings:** six findings with evidence, practical meaning and caveats.

## AI acknowledgement

I used generative AI (Claude, Anthropic) as support in this project:
- It helped to draft the project structure and the code for the data pipeline, charts and Streamlit app.
- It suggested and corrected wording for my explanations. I checked this against my notebook outputs and edited it.
- It explained statistical ideas, and helped me with Git, GitHub and running the app.

I ran and tested the code, checked the key figures against my outputs, and I can explain the analysis and the decisions in this project.
