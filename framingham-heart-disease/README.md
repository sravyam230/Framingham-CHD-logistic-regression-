# Predicting 10-Year Heart Disease Risk — Framingham Heart Study

A machine-learning project that predicts whether a patient will develop coronary heart
disease (CHD) within ten years, using the public **Framingham Heart Study** dataset. The
workflow covers data cleaning, exploratory data analysis, and training and testing a
**logistic regression** model in Python.

> Personal project exploring a classic epidemiological dataset. Not affiliated with any course.

## Overview

The [Framingham Heart Study](https://en.wikipedia.org/wiki/Framingham_Heart_Study) is a
cardiovascular cohort study running since 1948. This project uses a public extract of
4,240 patients with 15 clinical and lifestyle predictors to model the binary outcome
`TenYearCHD` (coronary heart disease within ten years).

Logistic regression is used because the target is binary: it models the probability of
the event, and its coefficients convert into interpretable **odds ratios** — which matters
for a clinical problem where you want to explain *why* a patient is flagged as high risk.

## Key results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic (plain) | 0.844 | 0.412 | 0.054 | 0.096 | 0.702 |
| **Logistic (balanced)** | 0.675 | 0.257 | **0.605** | 0.361 | 0.700 |

The dataset is **imbalanced** (only ~15% of patients develop CHD), so plain accuracy is
misleading: a model that predicts "no CHD" for everyone is already ~85% accurate. Both
models rank patients about equally well (ROC-AUC ~0.70), but the plain model barely flags
anyone (recall 5%). Using `class_weight="balanced"` lifts **recall to 61%**, so the model
actually catches most at-risk patients — the right trade-off for a screening tool, at the
cost of more false alarms.

**Strongest predictors:** age, systolic blood pressure, cigarettes per day, sex (male) and
glucose — consistent with established cardiovascular risk factors.

<p align="center">
  <img src="figures/02_risk_factors.png" width="70%"><br>
  <em>CHD rate rises sharply with age, blood pressure, smoking and comorbidities.</em>
</p>

<p align="center">
  <img src="figures/04_confusion_roc.png" width="80%"><br>
  <em>Confusion matrix (balanced model) and ROC curves.</em>
</p>

## Repository structure

```
.
├── framingham_heart_disease.ipynb   # main analysis notebook (run, with outputs)
├── src/
│   └── framingham_chd.py            # command-line version of the pipeline
├── data/
│   └── framingham.csv               # dataset (4,240 patients)
├── figures/                         # generated plots
├── requirements.txt
└── README.md
```

## How to run

```bash
# install dependencies
pip install -r requirements.txt

# option 1: open the notebook
jupyter notebook framingham_heart_disease.ipynb

# option 2: run the script (prints metrics, saves figures to figures/)
python src/framingham_chd.py
```

## Method

- **Cleaning.** About 14% of rows have a missing value. Rather than drop them (which would
  lose CHD cases we can't spare given the imbalance), missing values are imputed: the median
  for continuous measurements and the mode for the ordinal `education` code.
- **EDA.** Distributions, CHD rate across risk-factor bands, and a correlation heatmap. Age
  and systolic blood pressure show the strongest association with the outcome.
- **Modelling.** An 80/20 **stratified** train/test split; features standardised inside a
  `Pipeline` (fit on the training set only, so nothing leaks to the test set); logistic
  regression fit both plainly and with `class_weight="balanced"`.
- **Evaluation.** ROC-AUC, recall, precision, F1 and a confusion matrix, plus odds ratios
  for interpretation. Accuracy is reported but treated with caution because of the imbalance.

## Limitations and next steps

- The study is observational, so these are associations, not causal effects.
- Median imputation narrows the variance of the affected variables.
- Logistic regression is linear in the log-odds and does not capture interactions.

Natural extensions: tune the decision threshold for a target recall, compare against tree
based models (random forest, gradient boosting), and add cross-validation for a steadier
performance estimate.

## Data

Public extract of the Framingham Heart Study CHD dataset (4,240 patients, 16 columns),
included in `data/framingham.csv`. The Framingham Heart Study is conducted by the National
Heart, Lung, and Blood Institute in collaboration with Boston University.

## License

Released under the MIT License. See [LICENSE](LICENSE).
