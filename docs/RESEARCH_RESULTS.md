# Explainable and Fair AI for Consumer Credit Risk Assessment
## Empirical study using the UCI Default of Credit Card Clients dataset

**Status:** Predictive modeling, calibration analysis, subgroup error-rate analysis, and SHAP analysis completed as an exploratory study. Human-participant contestability research is designed but not conducted.

## 1. Research objective

This project investigates whether consumer credit default can be predicted accurately and whether model performance, probability calibration, and error rates differ across demographic subgroups. It compares an interpretable Logistic Regression baseline with XGBoost and uses SHAP to inspect feature contributions.

The broader research agenda asks whether explanations help affected people understand and contest automated decisions. This dataset supports predictive and subgroup analyses, but it does not contain participant responses or application approval decisions. Therefore, it cannot by itself answer the human contestability or approval-rate questions.

## 2. Dataset

Source: UCI Machine Learning Repository, **Default of Credit Card Clients** (30,000 records; original study concerns credit card clients in Taiwan).

The uploaded Excel file contained 30,000 observations and 25 columns after removing the two header rows. It includes:
- Credit limit (`LIMIT_BAL`)
- Sex, education, marriage, and age
- Repayment status for six prior months (`PAY_0`, `PAY_2`–`PAY_6`)
- Monthly bill amounts (`BILL_AMT1`–`BILL_AMT6`)
- Monthly payment amounts (`PAY_AMT1`–`PAY_AMT6`)
- Outcome: `default payment next month`

There were no missing values in the 30,000 rows used for this analysis. The observed default rate was **22.12%**.

The target is the dataset's recorded next-month default outcome. This is not the same as first-payment default, nor is it a general-purpose measure of every type of consumer credit risk.

## 3. Modeling design

### Target
`default payment next month`:
- 1 = default
- 0 = no default

### Predictors
The models used 19 predictors:
- `LIMIT_BAL`
- `PAY_0`, `PAY_2`, `PAY_3`, `PAY_4`, `PAY_5`, `PAY_6`
- `BILL_AMT1` through `BILL_AMT6`
- `PAY_AMT1` through `PAY_AMT6`

Customer ID was excluded. Sex, age, education, and marriage were excluded from model inputs and retained for subgroup evaluation. Payment-status variables were one-hot encoded in the Logistic Regression pipeline. Continuous financial variables were median-imputed and standardized for Logistic Regression. XGBoost was trained on the original numeric predictor values.

### Holdout split
- 70% training: 21,000 records
- 30% test: 9,000 records
- Stratified by the target
- `random_state=42`

The same held-out test records were used to evaluate both models. A probability threshold of 0.50 was used for threshold-based metrics. No hyperparameter search or cross-validation was performed; results are an initial benchmark, not a final optimized comparison.

## 4. Predictive performance

| Metric | Logistic Regression | XGBoost |
|---|---:|---:|
| ROC AUC | 0.7590 | **0.7770** |
| Accuracy | 0.8160 | **0.8170** |
| Precision (threshold 0.50) | 0.6612 | **0.6620** |
| Recall / true positive rate | 0.3451 | **0.3531** |
| False positive rate | 0.0502 | 0.0512 |
| False negative rate | 0.6549 | 0.6469 |
| F1 | 0.4535 | **0.4605** |
| Brier score | 0.1390 | **0.1358** |

### Interpretation
XGBoost had a modestly higher AUC, accuracy, precision, recall, and F1, and a lower Brier score in this holdout split. The difference in AUC was 0.018. Both models had low recall at the 0.50 threshold: they missed approximately 65% of actual defaults. Accuracy alone would therefore give an incomplete picture of performance.

The threshold is a research setting, not a recommended lending or collections threshold. A real decision system would require a decision-cost analysis, validation, governance, and legal review.

## 5. Calibration analysis

Calibration asks whether predictions assigned a given probability correspond to approximately the same observed event frequency.

Ten quantile-based probability bins were used. Expected Calibration Error (ECE) was calculated as the weighted average absolute difference between each bin's mean predicted probability and observed default rate. ECE depends on the binning scheme and should not be treated as a universal score.

| Model | Brier score | ECE (10 quantile bins) |
|---|---:|---:|
| Logistic Regression | 0.1390 | 0.0185 |
| XGBoost | **0.1358** | **0.0115** |

XGBoost had lower Brier score and lower ECE in this analysis. The calibration curves show the observed default rate against mean predicted probability in each quantile bin. Some deviation remains, especially in the highest-risk bins. These results suggest XGBoost was better calibrated on this test split under the chosen measures; they do not establish calibration stability across time or populations.

See `calibration_curves.png` and the `Calibration` sheet in the results workbook.

## 6. Subgroup error-rate analysis

Demographic attributes were not used as model predictors. They were used after prediction to compare subgroup outcomes on the held-out test set. The tables below report XGBoost results at the 0.50 threshold.

### Sex

| Dataset code | Test n | Observed default rate | FPR | FNR |
|---|---:|---:|---:|---:|
| Female (code 2) | 5,437 | 21.0% | 5.1% | 63.5% |
| Male (code 1) | 3,563 | 23.9% | 5.2% | 66.4% |

The FPR difference was about 0.2 percentage points and the FNR difference about 2.9 percentage points in this test split.

### Age

| Age group | Test n | Observed default rate | FPR | FNR |
|---|---:|---:|---:|---:|
| 21–29 | 2,882 | 22.5% | 6.7% | 60.3% |
| 30–39 | 3,332 | 19.8% | 3.9% | 69.1% |
| 40–49 | 1,958 | 23.9% | 4.8% | 65.8% |
| 50+ | 828 | 26.0% | 5.6% | 61.9% |

The largest FPR difference across these age groups was about 2.8 percentage points. The largest FNR difference was about 8.9 percentage points.

### Education

Education categories in the source file include small and unknown-coded groups. The groups with the largest test samples were:
- Graduate school (code 1): n=3,206; FPR 3.3%; FNR 70.5%.
- University (code 2): n=4,197; FPR 5.9%; FNR 61.7%.
- High school (code 3): n=1,477; FPR 7.3%; FNR 63.1%.

Other and unknown-coded categories have small sample sizes (including groups with n=2, n=14, and n=35). Their error-rate estimates are unstable and should not be interpreted as reliable group comparisons. The source's education coding should be checked against the original codebook before publication.

### Fairness interpretation and limits

These results are subgroup performance diagnostics, not proof that the system is fair or unfair. They show that error rates differ across some observed groups, especially age and education groups. Differences may reflect the underlying outcome prevalence, data quality, sample size, historical patterns, or model behavior.

This dataset includes a sex variable and age, but it does **not** include race or ethnicity. It is an older Taiwan-based dataset, so findings should not be generalized to current US lending or US legal protected classes. It contains existing cardholders, not all applicants or rejected applicants. Consequently:
- Approval-rate fairness cannot be measured.
- Race/ethnicity fairness cannot be measured.
- These analyses do not substitute for a legal assessment.
- No causal claim can be made from subgroup differences.

Fairlearn was not installed in the analysis environment. The subgroup FPR, FNR, TPR, and predicted-high-risk rates were calculated directly from the held-out predictions using standard confusion-matrix definitions. Do not state that Fairlearn was used for these reported results.

## 7. Explainability with SHAP

TreeSHAP was applied to 1,000 held-out test records for XGBoost. The largest mean absolute SHAP contributions were:

| Feature | Mean absolute SHAP value |
|---|---:|
| `PAY_0` | 0.4999 |
| `LIMIT_BAL` | 0.1904 |
| `BILL_AMT1` | 0.1439 |
| `PAY_AMT2` | 0.1033 |
| `PAY_AMT3` | 0.1001 |
| `PAY_2` | 0.0953 |
| `PAY_AMT1` | 0.0825 |
| `PAY_3` | 0.0800 |

Recent repayment status (`PAY_0`) was the strongest contributor in this sample. SHAP values describe how features contribute to the model's predictions; they do not establish causation, fairness, or whether a customer can understand the explanation.

See `shap_feature_importance.png`.

## 8. Contestability: proposed human-participant study (not conducted)

The current dataset cannot answer whether people understand or can challenge explanations. That requires a separate human-participant study.

### Proposed question
Do plain-language explanations help people understand an automated credit-risk assessment, identify incorrect or missing information, and identify evidence that could support a review?

### Proposed design
Use fictional applicants and synthetic records, not actual customer data. Randomly assign participants to one of two conditions:
1. Decision-only condition: participant sees the outcome and basic application information, without a feature explanation.
2. Explanation condition: participant sees the same information plus a plain-language explanation of the main factors influencing the model output.

The explanation should not imply that a model prediction is an actual lender approval or denial. Participants should be told that scenarios are fictional and that model outputs are not financial advice.

### Proposed measures
- **Decision comprehension:** Can the participant accurately describe why the model produced the result?
- **Error detection:** Can the participant identify a deliberately inserted incorrect or missing record?
- **Contestability knowledge:** Can the participant identify what additional evidence could challenge the result or request human review?
- **Trust calibration:** Does the participant recognize when the explanation is incomplete or uncertain?

Compare performance between conditions using pre-specified scoring rubrics. Report effect sizes and uncertainty, not only statistical significance. Pilot the questions before the full study.

### Example survey tasks
1. In your own words, what were the main factors behind this model result?
2. Which information, if any, appears missing or inconsistent?
3. What document or evidence would you ask to have reviewed?
4. How confident are you that you understand the model's explanation? (e.g., 1–5 scale)
5. What would you do if you believed the information was wrong?

A formal protocol, recruitment plan, consent process, accessibility review, and Institutional Review Board (IRB) approval are required before recruiting participants or collecting research data. No participant study or Qualtrics data collection has been performed for this project.

## 9. What this project answers

| Research component | Status | Evidence |
|---|---|---|
| Predictive accuracy | Completed exploratory analysis | AUC, precision, recall, accuracy |
| Calibration | Completed initial analysis | Brier score, ECE, calibration curves |
| Subgroup fairness diagnostics | Completed initial analysis | FPR/FNR by sex, age, education |
| Explainability | Completed initial analysis | TreeSHAP feature contributions |
| Approval-rate fairness | Not possible with this dataset | No application approval outcomes |
| Race/ethnicity fairness | Not possible with this dataset | No race/ethnicity fields |
| Contestability | Proposed, not conducted | Requires human-participant study |

## 10. Limitations and next steps

1. **Dataset age and geography:** The data are from Taiwan and are not representative of current US consumer lending.
2. **Existing cardholders:** Application approval and rejection outcomes are unavailable.
3. **Limited demographic coverage:** No race or ethnicity fields are present.
4. **Single random holdout:** Use repeated cross-validation and, where possible, temporal validation for stronger evidence.
5. **Threshold dependence:** FPR/FNR and high-risk flag rates depend on the selected 0.50 threshold. Explore threshold sensitivity and decision costs.
6. **Model tuning:** Hyperparameters were not optimized. Treat the model comparison as a baseline.
7. **Calibration stability:** Validate calibration across time and subgroups before interpreting risk probabilities operationally.
8. **Fairness interpretation:** Report uncertainty intervals and group sample sizes; investigate multiple fairness criteria rather than declaring a model fair based on one metric.
9. **Contestability:** Conduct a separate IRB-approved study with synthetic scenarios and human participants.
10. **Responsible use:** These models are for research and learning only, not for actual credit approval, pricing, collections, or other decisions about individuals.

## 11. Tools actually used

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- SHAP
- Matplotlib

Fairlearn, LIME, and Qualtrics were not used to generate the completed results. Fairlearn can be used in a follow-up implementation to calculate and visualize group metrics; Qualtrics can be used only after the human-study protocol and required approvals are in place.

## 12. Main conclusion

In this initial experiment, XGBoost modestly outperformed Logistic Regression on AUC and Brier score. However, both models missed many actual defaults at the 0.50 threshold. Subgroup analysis found differences in error rates across age and education groups, while sex-group error rates were closer in this particular test split. These are diagnostics, not proof of fairness. SHAP identified prior repayment status as the strongest contributor to XGBoost predictions.

The work establishes a practical starting point for the proposed PhD agenda: predictive performance and technical explanations can be evaluated with historical data, but demographic fairness requires careful group definitions and broader validation, while contestability requires a separate study with people. The next step is to move from model evaluation toward testing whether explanations help affected individuals understand, question, and seek review of automated decisions.
