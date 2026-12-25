# LoanGuard: Early Warning for Problem Loans

Final project for the Building AI course

## Summary

LoanGuard is an AI-based early warning system that predicts which bank loans are likely to become non-performing (NPL, 90+ days overdue) 3–6 months before it happens, so that credit officers can contact borrowers early and agree on restructuring instead of collecting bad debt.

## Background

Non-performing loans are one of the biggest risks for banks and microfinance organizations, especially in fast-growing credit markets such as Uzbekistan, where retail and SME lending has grown very quickly.

Problems this idea addresses:
* banks usually notice a problem loan only after the borrower is already 30–90 days late, when it is hard to fix
* credit officers have hundreds of loans each and cannot monitor every borrower manually
* rule-based scoring is done only once, at loan approval, and does not update as the borrower's situation changes
* late reaction leads to higher provisions, lower profit, and more stress for borrowers

My personal motivation: I work as an AI engineer and build backend and analytics systems on top of credit portfolio data. I see every day how much information is already stored in the portfolio and how little of it is used to predict problems in advance.

## How is it used?

1. Every night LoanGuard reads the latest snapshot of the credit portfolio (payments, balances, overdue days, collateral, borrower and loan attributes).
2. A machine learning model calculates for every active loan the probability that it will become NPL in the next 3 and 6 months.
3. Loans are ranked by risk and shown on a dashboard for the risk management department and for each credit officer (only their own borrowers).
4. For each high-risk loan the system shows the top reasons (for example "payments getting later every month", "balance growing in other loans", "sector under stress"), so the officer understands *why* it was flagged.
5. The officer contacts the borrower, offers payment holidays or restructuring, and records the outcome, which is later used to retrain the model.

Users:
* credit officers – daily list of borrowers to call
* risk managers – portfolio-level view by branch, product and region
* management – forecast of future NPL ratio and provisions

```
# simplified scoring idea
features = build_features(loan_history, last_n_months=12)
p_npl_3m = model.predict_proba(features)[:, 1]
watchlist = loans[p_npl_3m > threshold].sort_values("p_npl_3m", ascending=False)
explain = shap_values(model, features[watchlist.index])
```

## Data sources and AI methods

Data comes from the bank's own systems; no external personal data is needed for the first version.

| Data | Examples |
| ----------- | ----------- |
| Loan portfolio snapshots | balance, overdue days, interest rate, term, product type |
| Payment history | date and amount of every payment, delay patterns |
| Borrower attributes | sector, region, loan count, income band (no sensitive attributes) |
| Macro data (public) | inflation, exchange rate, sector statistics from the Central Bank and Statistics Agency |

AI methods:
* **Supervised learning (classification)** – gradient boosted trees (LightGBM / XGBoost) and logistic regression as a baseline; label = loan became 90+ days overdue within N months
* **Feature engineering on time series** – trends in delay days, payment ratio, number of missed payments in the last 3/6/12 months
* **Explainability** – SHAP values to show the main reasons for each prediction
* **Evaluation** – ROC-AUC, precision/recall at the top of the watchlist, calibration, and out-of-time validation (train on older months, test on newer ones)

## Challenges

* The model does not solve the root causes of default (job loss, business failure); it only gives time to react.
* Data quality: missing or inconsistent historical records can make predictions unreliable.
* Concept drift: economic shocks change borrower behavior, so the model must be monitored and retrained regularly.
* Ethics and fairness: the model must not discriminate by gender, age, ethnicity or other protected attributes, directly or through proxies; such features are excluded and results are checked for bias.
* Privacy: borrower data must stay inside the bank, with access control and anonymization for model development.
* The prediction must support human decisions, not replace them – a high score should lead to a helpful conversation with the borrower, not to automatic penalties.

## What next?

* Pilot on one product (e.g. consumer loans) in one branch and compare NPL rates with a control group.
* Add new signals: transaction data from current accounts, card spending, and text from officers' notes (NLP).
* Recommend the best action for each borrower (call, restructuring, payment holiday) using uplift modeling.
* Needed help: close cooperation with risk management and credit officers, and support from IT security and legal on data access.

## Acknowledgments

* Inspired by the Building AI and Elements of AI courses by Reaktor and the University of Helsinki
* Ideas on explainability: [SHAP library by Scott Lundberg](https://github.com/shap/shap) / MIT licence
* [LightGBM](https://github.com/microsoft/LightGBM) by Microsoft / MIT licence
