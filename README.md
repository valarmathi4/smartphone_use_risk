# Smartphone-Use Risk Classification: Reproducibility Repository

## Overview

This repository contains the source code, independent reproducibility notebooks, and experimental results for the research study **"Classifying Smartphone-Use Risk Categories in Adolescent Records: A Methodological Study."**

The study evaluates four machine learning and deep learning approaches for classifying smartphone-use risk categories using the Teen Smartphone Usage and Addiction Impact Dataset.

The repository is organized to support transparent inspection and reproduction of the reported experiments.

## Models Evaluated

Four models are implemented and evaluated:

1. Support Vector Machine (SVM)
2. TabTransformer
3. ACAT
4. CAFO-HL

Each model has a separate Jupyter notebook to facilitate independent execution and evaluation.

## Repository Structure

```text
smartphone_use_risk/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── notebooks/
│   ├── 01_SVM_Reproducibility.ipynb
│   ├── 02_TabTransformer_Reproducibility.ipynb
│   ├── 03_ACAT_Reproducibility.ipynb
│   └── 04_CAFO_HL_Reproducibility.ipynb
│
├── src/
│   ├── reproducibility_common.py
│   ├── torch_models.py
│   └── combine_and_test.py
│
├── data/
│   └── README.md
│
├── results/
│   ├── Four_Model_Comparison.csv
│   ├── Corrected_Statistical_Tests.csv
│   └── Model-specific result files
│
└── docs/
    └── REPRODUCIBILITY_NOTES.md
```

## Dataset Information

**Dataset:** Teen Smartphone Usage and Addiction Impact Dataset

**Source:** [Kaggle Dataset](https://www.kaggle.com/datasets/sumedh1507/teen-phone-addiction)

- Records: 3,000
- Predictor features: 21
- Target categories: Absence, Mild, Moderate, and Severe.

The original dataset is not redistributed in this repository. Researchers should obtain it from the original Kaggle source and follow its applicable licence and usage conditions.

Refer to `data/README.md` for dataset preparation instructions.

## Experimental Methodology

The experiments use a shared repeated stratified cross-validation strategy.

- Cross-validation: Repeated Stratified 5-Fold Cross-Validation
- Number of repeats: 5
- Total evaluation folds: 25
- Random seed: 42
- Evaluation approach: Out-of-fold predictions

The same fold assignments are used across the four models to support comparable evaluation.

## Evaluation Metrics

The following metrics are reported:

- Accuracy
- Macro F1-score
- Balanced accuracy
- Class-wise precision
- Class-wise recall
- Class-wise F1-score

## Experimental Results

The following table summarizes the mean performance across the 25 evaluation folds.

| Model | Accuracy | Macro F1 | Balanced Accuracy |
|---|---:|---:|---:|
| SVM | 0.893800 | 0.762679 | 0.771605 |
| TabTransformer | 0.938533 | 0.862975 | 0.893970 |
| ACAT | 0.942667 | 0.846910 | 0.877268 |
| CAFO-HL | 0.926467 | 0.799495 | 0.858078 |

ACAT achieved the highest mean accuracy, while TabTransformer achieved the highest mean Macro F1-score and balanced accuracy.

## Statistical Analysis

Corrected resampled paired t-tests were used for pairwise model comparisons. A global Holm correction was applied across 18 statistical tests to account for multiple comparisons.

The statistical results are provided in the `results/` directory.

## Reproducibility Instructions

### 1. Clone the repository

```bash
git clone https://github.com/valarmathi4/smartphone_use_risk.git
cd smartphone_use_risk
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Obtain the dataset

Download the dataset from its original Kaggle source and follow the instructions in `data/README.md`.

Place the required dataset file in the location expected by the notebook.

### 4. Run the notebooks

Open and execute the four notebooks independently:

- `notebooks/01_SVM_Reproducibility.ipynb`
- `notebooks/02_TabTransformer_Reproducibility.ipynb`
- `notebooks/03_ACAT_Reproducibility.ipynb`
- `notebooks/04_CAFO_HL_Reproducibility.ipynb`

The shared modules required by the notebooks are available in `src/`.

### 5. Examine the results

The `results/` directory contains model summaries, fold-level metrics, pooled classification reports, predictions, confusion matrices, and statistical comparisons where available.

## Limitations

- The experiments use a single publicly available dataset.
- The dataset has an imbalanced target-class distribution.
- External dataset validation has not been established.
- The findings should not be interpreted as clinical diagnoses or as evidence of clinical validity.
- Results should be interpreted within the dataset and experimental protocol used in this study.

## Research Reproducibility

The repository is intended to provide transparent access to the model implementations, experimental configurations, evaluation outputs, and statistical comparisons used in the study.

Researchers and reviewers are encouraged to inspect the notebooks and verify the reported results independently.

## Citation

If you use this repository in your research, please cite the associated research article:

**Classifying Smartphone-Use Risk Categories in Adolescent Records: A Methodological Study.**


## License

A repository licence should be added after confirming the licensing conditions of the code and any third-party components used in this project.
