# Explainable Health ML

A reproducible educational machine-learning lab for predicting missed outpatient appointments in a **fully synthetic** dataset. No patient records, clinical validation, operational deployment or unpublished research data are included.

## Reproduce

Python 3.11–3.13; direct dependencies pinned to versions used locally. From the repository root:

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_lab.py --out reports
```

Open `reports/index.html` in a browser. The bundled `docs/index.html` is a static interactive report using precomputed results; it does not run inference or accept patient data. Publish through GitHub Pages from `main` / `docs`. Change the simulation using `--n` and `--seed`; small or unlucky samples may have insufficient events for stratified CV. No trained model binary is published. Direct dependency pins do not lock all transitive packages or guarantee byte-identical results across platforms.

## Design and leakage prevention

Each of 2,400 fictional people has one appointment. Six predictors are available before the visit: age, travel time, booking lead time, prior missed visits, reminder indicator and access barrier indicator. The outcome is sampled from an explicitly simulated logistic risk function with an interaction. Three numeric features receive randomly masked entries. No IDs, outcome-derived or post-visit variables enter the model. No claim is made that this data-generating process represents real healthcare.

- 60% training (1,440), 20% calibration (480), 20% untouched test (480), stratified by outcome.
- Median imputation and (for logistic regression) scaling are fitted within each training fold via scikit-learn pipelines.
- Four-fold stratified CV tunes logistic C and random forest tree depth/minimum leaf size using ROC-AUC. Select the model with highest mean CV AUC, not test results. CV tuning scores are not unbiased generalization estimates.
- Fit a separate sigmoid calibrator (logistic regression of outcome on clipped model log-odds, weak L2 regularization) on calibration data only. Evaluate both raw models, selected calibrated model and training-prevalence baseline on the held-out test set. The calibrated model is the prespecified explanation target; calibration need not improve held-out scores.
- Fixed illustrative threshold 0.30, not optimized; no claim of clinical utility. ROC-AUC, average precision, Brier score, log loss, sensitivity, specificity and confusion counts are reported. Reliability diagram uses quantile bins (ties can reduce bin count). No uncertainty intervals or external validation.

## Default simulation results

The two CV scores are practically tied (~0.754); random forest wins by the prespecified maximum rule (difference ~0.00003). Logistic regression has slightly higher test AUC, but the test set is not used to switch models. Calibrated random forest test AUC 0.779, AP 0.559, Brier 0.146, sensitivity 0.566 and specificity 0.834. Calibration slightly worsens Brier and log loss on this particular test set. These are simulated performance figures, not evidence of clinical validity. Small changes in software or seeds may change the selected model.

## Explainability

Permutation feature importance is the decrease in held-out ROC-AUC from shuffling one feature eight times; SD describes shuffle variability, not confidence intervals. Negative importance can occur. Correlated predictors can share or mask importance.

`ml.shapley` computes **exact finite-background interventional Shapley (SHAP) values** for the calibrated model's predicted probability. It enumerates all 64 coalitions of six features, averaging predictions with absent features jointly replaced by values from 32 fixed training background rows. Coalition weights are `1 / (d * choose(d-1, k))`. For each of eight predetermined test examples, the base value plus the contributions equals its predicted probability to numerical tolerance. This is an original small exact algorithm, not the SHAP package or TreeSHAP. Exactness refers to the chosen finite-background game, not population or conditional SHAP. Feature dependence can produce unrealistic combinations; attributions are model explanations, not causal effects or individual risk estimates validated in practice.

Subgroup results for age bands and access barrier are descriptive; groups across dimensions overlap, small counts and sampling uncertainty matter. No fairness certification, protected-attribute adjustment, causal analysis, threshold fairness or operational decision policy is provided.

## Files and validation

- `ml.py`: generation, splitting, pipelines, calibration, metrics and explanations.
- `run_lab.py`: end-to-end simulation, export and report generation.
- `template.html`: browser report template.
- `docs/`: static report, ROC/PR/calibration/importance PNGs, results JSON and synthetic test prediction CSV.
- `tests/test_ml.py`: 20 tests covering disjoint splits, preprocessing, calibration, metric fixtures, exact Shapley additivity and permutation importance. CI runs tests and a reduced-size end-to-end simulation on Python 3.11–3.13.

AI coding assistance was used. Review and understand the implementation before adapting. For real data, require lawful governance, representative independent validation, confidence intervals, clinically justified decisions, domain review, monitoring and deployment safeguards.

## References

- scikit-learn probability calibration: https://scikit-learn.org/stable/modules/calibration.html
- scikit-learn permutation importance: https://scikit-learn.org/stable/modules/permutation_importance.html
- SHAP exact explainer: https://shap.readthedocs.io/en/latest/example_notebooks/api_examples/explainers/Exact.html
