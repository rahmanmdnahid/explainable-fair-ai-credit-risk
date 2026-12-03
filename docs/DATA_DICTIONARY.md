# Data dictionary and feature design

## Outcome
- `default payment next month`: binary outcome; 1 indicates default next month and 0 indicates no default next month.

## Predictors used by the baseline models (19)
- `LIMIT_BAL`: credit limit.
- `PAY_0`, `PAY_2`, `PAY_3`, `PAY_4`, `PAY_5`, `PAY_6`: repayment status variables.
- `BILL_AMT1` through `BILL_AMT6`: monthly bill statement amounts.
- `PAY_AMT1` through `PAY_AMT6`: monthly payment amounts.

## Post-hoc subgroup fields (not model inputs)
- `SEX`
- `AGE`
- `EDUCATION`

Customer ID and demographic fields are excluded from model predictors. Sex, age, and education are retained for post-hoc subgroup diagnostics.

## Important limitations
The data describe existing credit-card clients in Taiwan. They are not a current US applicant sample. The dataset does not contain rejected applicants, race/ethnicity, or credit approval outcomes. Therefore, this project cannot estimate approval-rate disparities or establish fairness across all legally or socially relevant groups.
