Customer churn prediction determines how retention campaigns are targeted, yet comparisons of algorithms on tabular data usually rest on metric differences without statistical testing or monetary evaluation.

Comparisons of XGBoost, LightGBM, and CatBoost are often made on a single split, without correction for multiple comparisons and without translating the difference into profit, so it remains unclear whether the superiority of one algorithm is reproducible and what it gives to the business.

This study compares three gradient boosting implementations with logistic regression on the Telco Customer Churn dataset, testing the statistical significance of differences and evaluating the business effect.

The experiments use 7043 observations (19 features, churn rate 0.2654), a stratified 80/20 split, two preprocessing variants, Optuna tuning, thresholds selected on out-of-fold predictions, repeated 5×5 cross-validation, the corrected resampled t-test, bootstrap on the test set, the exact McNemar test with Holm correction, SHAP, and profit per customer under scenario assumptions.

After Holm correction, ROC-AUC differences between boosting models and logistic regression are not significant (p_holm at least 0.1134), nor are differences among boosting algorithms; PR-AUC (0.6675 versus 0.6271, p_holm 0.0016) and profit per customer for XGBoost and LightGBM (11.92 versus 10.72, p_holm 0.0252) differ significantly. Categorical encoding has no effect on the result.

The choice of a particular boosting implementation is not statistically justified, while the business effect is driven by the threshold and the business scenario; models should be compared by PR-AUC and profit with confidence intervals and correction for multiple comparisons.
