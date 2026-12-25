# Assumptions and Checks

- We assume features `f0` to `f11` are covariates measured prior to treatment assignment.
- We check that randomisation is balanced across `f0` to `f11` by predicting treatment from covariates and ensuring the AUC is ~0.5.
- We deliberately exclude post-treatment features (such as `exposure` or `conversion`) from the models. Including `exposure` artificially inflates AUC when predicting treatment (verified by mutation test).
- **Caveat:** The Criteo dataset subsamples non-uniformly. Consequently, the lift metric should be considered a benchmark for model comparison, rather than an unbiased estimate of the advertiser's ROI.
