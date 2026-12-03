# Explainable AI for Predictive Lease Default Risk and Financial Risk Assessment

Research portfolio project examining lease-to-own agreement charge-off risk using machine learning, competing-risk analysis, dealer-adjusted statistical comparisons, and explainable AI.

## Privacy
This package contains aggregate findings only. It excludes raw company data, names, emails, account/agreement numbers, dealer IDs, and identifiable records. Confirm employer authorization before publishing company-specific findings.

## Main findings
- Original dataset: 68,655 agreements.
- Survival-analysis population: 68,617 after excluding 38 invalid date sequences.
- Survival events: 13,377 charge-offs; 32,057 competing closures; 23,183 right-censored.
- Fixed 24-month cohort: 39,076 agreements; 9,255 charge-offs (23.68%).
- CatBoost 2024 chronological test: ROC-AUC 0.5174; PR-AUC 0.0900. The model did not demonstrate reliable out-of-time prediction.
- Matched post-24-month cohort analysis: adjusted 2024-versus-2023 odds ratio approximately 4.33. This is an observational association, not causal evidence.
- Aalen–Johansen analysis accounted for competing closure outcomes.

## Repository
- `docs/`: methodology, results, discussion, data dictionary, limitations, reproducibility.
- `notebooks/research_summary.ipynb`: public-safe research summary notebook.
- `src/final_audit.py`: reference audit for prepared in-memory dataframes.
- `results/`: aggregate result tables.
- `figures/`: placeholder and instructions for sanitized figures.

## Important interpretation
The 24-month negative class means **no observed charge-off within 24 months**, not successful repayment. This project does not claim to have produced a production-ready prediction model.

## Reproducibility limitation
This is a reconstructed public-safe project package based on the results and methodology available in the conversation. It does not include the original raw data, complete executed Colab notebook/code history, fitted models, or original chart files. It is therefore not a full computational reproduction.
