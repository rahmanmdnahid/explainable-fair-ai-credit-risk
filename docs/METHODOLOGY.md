# Methodology and interpretation guide

- **Target:** `default payment next month` (1 = default; 0 = no default).
- **Predictors:** credit limit, six repayment-status variables, six bill amounts, and six payment amounts.
- **Excluded from model inputs:** customer ID and demographic variables. Sex, age, and education are retained for post-hoc subgroup diagnostics.
- **Split:** stratified 70/30 train/test; random state 42.
- **Threshold:** 0.50 for threshold-dependent metrics.
- **Calibration:** Brier score, calibration curves, and 10-bin ECE. ECE depends on binning.
- **Fairness diagnostics:** FPR/FNR and predicted-high-risk rates by group, with sample sizes and observed outcome rates. These diagnostics do not establish legal or normative fairness.
- **Explainability:** mean absolute SHAP values summarize feature contribution magnitude; they do not show causality or customer comprehension.
- **Contestability:** proposed future human-participant study only; requires ethics review and IRB approval before recruitment.

The model script is a documented baseline implementation. Exact results can vary with package
versions and configuration; compare its new outputs with the historical exploratory results
in `RESEARCH_RESULTS.md`.
