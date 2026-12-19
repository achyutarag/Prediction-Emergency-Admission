# Income and Emergency Admission for Hypertensive Crisis: A Descriptive Reanalysis

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)](https://jupyter.org)

## Overview

This project started as an attempt to predict emergency department (ED) admission for hypertensive crisis using logistic regression and random forest models. Those models reported ~99.99% accuracy and ~1.00 ROC AUC. **That result was an artifact of how I rebuilt row-level data from a published summary table, and it is not evidence that admission is predictable.**

The notebook now does three things:

1. **Describes the source data.** The published table gives only marginal counts per income quartile, not how patient characteristics combine, and its counts are survey-weighted (33,727 weighted visits vs. 7,609 unweighted in the paper).
2. **Audits the original result.** It reproduces the near-perfect scores, then shows with a label-permutation control that performance falls to the base rate (accuracy ~0.53, AUC ~0.50). The perfect score comes from row-order alignment between features and labels, not from signal. This is a construction artifact, not classic target leakage.
3. **Analyzes what the table supports.** It compares admission rates across income quartiles with confidence intervals, odds ratios, a chi-square test, and a survey-weight sensitivity check.

> **Original version:** my first attempt, which reported 99.99% accuracy, is kept for transparency in [`archive/original_classifier_INVALID.ipynb`](archive/original_classifier_INVALID.ipynb) with a warning at the top. Its results are not valid; the main points of what went wrong and what replaced it are below.

## Key Results

| Income quartile | Admitted | Visits (weighted) | Admission rate |
|---|---|---|---|
| Q1 (<$43k) | 6,446 | 13,191 | 48.9% |
| Q2 ($43-54k) | 3,748 | 8,889 | 42.2% |
| Q3 ($54-71k) | 2,941 | 6,400 | 46.0% |
| Q4 (>$71k) | 2,608 | 5,247 | 49.7% |

- The pattern is non-monotonic: Q2 is lowest and Q4 highest.
- Simple tests on weighted counts overstate certainty. The paper's design-based p-value for disposition is 0.03, and my chi-square tests cannot model the NEDS survey design (strata, clusters, weights). Treat these results as descriptive.
- Earlier "top predictors"
