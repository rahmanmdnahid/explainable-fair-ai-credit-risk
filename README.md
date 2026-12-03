# Explainable and Fair AI for Consumer Credit Risk Assessment

**Independent research portfolio project**  
**Methods:** Logistic Regression · XGBoost · Calibration · Group-level error analysis · SHAP  
**Dataset:** UCI Default of Credit Card Clients (30,000 observations; Taiwan)

## Project overview

This project explores how machine-learning models predict next-month credit-card default and how their behavior can be examined beyond overall accuracy. It compares Logistic Regression and XGBoost, evaluates probability calibration, audits false-positive and false-negative rates across selected demographic groups, and uses SHAP to inspect feature contributions.

The project is an exploratory academic study. It is **not** a production credit-scoring model, does not establish that a model is fair, and should not be used to make decisions about real individuals.

## Research questions

1. How do Logistic Regression and XGBoost compare when predicting next-month credit-card default?
2. How reliable are the predicted probabilities?
3. Do false-positive and false-negative rates differ across sex, age, and education subgroups?
4. Which variables contribute most to XGBoost predictions according to SHAP?
5. As proposed future work, can plain-language explanations help people understand and contest automated financial risk assessments?

The human-participant study in question 5 is proposed future work only; it has not been conducted.

## Repository structure

```text
Explainable-Fair-AI-Credit-Risk/
│
├── data/
│   ├── default_of_credit_card_clients.xls
│   └── README.md
│
├── docs/
│   ├── METHODOLOGY.md
│   ├── RESEARCH_RESULTS.md
│   ├── DATA_DICTIONARY.md
│   └── COMMITTEE_DEFENSE_GUIDE.md
│
├── notebooks/
│   ├── 01_research_walkthrough.ipynb
│   └── README.md
│
├── reports/
│   └── PROJECT_REPORT.md
│
├── results/
│   ├── figures/
│   └── tables/
│
├── src/
│   └── run_analysis.py
│
├── .gitignore
├── CITATION.cff
├── requirements.txt
└── README.md
```

## Dataset

The project uses the public [UCI Default of Credit Card Clients dataset](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients). The target is `default payment next month`.

The sample represents existing credit-card clients in Taiwan. It is not a current US applicant dataset, contains no rejected-applicant records, and has no race/ethnicity variables. These limits matter when interpreting generalizability and fairness.

## Methods

- **Logistic Regression:** conventional baseline.
- **XGBoost:** tree-boosting comparison model.
- **Predictors:** credit limit, repayment status, bill amounts, and payment amounts.
- **Excluded from model inputs:** customer ID and demographic fields.
- **Subgroup diagnostics:** sex, age, and education, using post-hoc FPR/FNR comparisons.
- **Calibration:** Brier score, calibration curves, and ECE.
- **Explainability:** SHAP feature-contribution analysis.

The archived exploratory analysis used a stratified 70/30 train/test split, random state 42, and a 0.50 classification threshold.

## Archived exploratory results

| Metric | Logistic Regression | XGBoost |
|---|---:|---:|
| ROC-AUC | 0.7590 | 0.7770 |
| Accuracy | 0.8160 | 0.8170 |
| Precision | 0.6612 | 0.6620 |
| Recall | 0.3451 | 0.3531 |
| Brier score | 0.1390 | 0.1358 |
| ECE (10 quantile bins) | 0.0185 | 0.0115 |

These values are from the archived exploratory analysis. The included script is a clean baseline implementation and may produce somewhat different metrics when rerun. Do not describe a new run as an exact reproduction unless the results have been checked.

## Run the analysis

### 1. Create an environment

```bash
python -m venv .venv
```

Activate it:

**Windows**
```powershell
.venv\Scripts\activate
```

**macOS/Linux**
```bash
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run

From the repository root:

```bash
python src/run_analysis.py --data data/default_of_credit_card_clients.xls
```

Optional threshold:

```bash
python src/run_analysis.py --data data/default_of_credit_card_clients.xls --threshold 0.40
```

The script writes generated figures to `results/figures/` and CSV tables to `results/tables/`.

## How to navigate this project

| If you want to understand… | Open |
|---|---|
| The full project and how to run it | `README.md` |
| Dataset variables and feature choices | `docs/DATA_DICTIONARY.md` |
| Research design and evaluation | `docs/METHODOLOGY.md` |
| Archived findings and interpretation | `docs/RESEARCH_RESULTS.md` |
| Formal project narrative | `reports/PROJECT_REPORT.md` |
| Guided interactive walkthrough | `notebooks/01_research_walkthrough.ipynb` |
| Reproducible analysis code | `src/run_analysis.py` |
| Figures and numerical tables | `results/` |

## Limitations and responsible interpretation

- Historical data from Taiwan; generalization to current US credit decisions is not established.
- The archived analysis uses one random holdout split, not temporal validation or repeated cross-validation.
- No rejected applicants, approval decisions, race, or ethnicity are available.
- FPR/FNR differences are diagnostic signals, not proof of discrimination or causation.
- SHAP describes model contribution patterns, not causal effects or customer understanding.
- The human-participant study is proposed future work and requires ethics review and IRB approval before any recruitment or data collection.
- This model must not be used for actual credit approval, pricing, collections, or individual decisions.

## Data privacy

Only the public UCI dataset is included. No Payvantage or other employer/customer data is part of this repository. Keep confidential work data out of public GitHub.

## Citation

See [`CITATION.cff`](CITATION.cff) and the UCI dataset page. If you publish or extend this project, update the citation metadata and document your changes.
