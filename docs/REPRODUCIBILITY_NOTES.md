# Reproducibility Notes

## Research Overview

This repository provides the implementation and experimental
results for smartphone-use risk classification.

## Models

Four models are evaluated:

1. Support Vector Machine (SVM)
2. TabTransformer
3. ACAT
4. CAFO-HL

## Experimental Setup

- Dataset: Teen Smartphone Usage and Addiction Impact Dataset
- Number of records: 3,000
- Predictor features: 21
- Target classes: Absence, Mild, Moderate, Severe
- Validation: Repeated Stratified 5-Fold Cross-Validation
- Repeats: 5
- Total evaluation folds: 25
- Random seed: 42

## Evaluation Metrics

- Accuracy
- Macro F1-score
- Balanced accuracy
- Class-wise precision, recall and F1-score

## Statistical Analysis

Corrected resampled paired t-tests were used for model
comparisons, with global Holm correction across 18 tests.

## Reproduction Instructions

1. Install dependencies using requirements.txt.
2. Download the original dataset from Kaggle.
3. Follow the dataset instructions in data/README.md.
4. Run the four notebooks independently.
5. Compare generated outputs with the supplied results.

## Important

Results should be interpreted in the context of the
dataset and validation methodology. External validation
is required before broader generalization.
