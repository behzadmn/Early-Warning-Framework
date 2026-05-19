
# Banking Early Warning System (EWS)

## Overview
This repository provides a reproducible experimental framework for developing and evaluating machine learning models for a Banking Early Warning System (EWS). The project demonstrates how classical machine learning algorithms can be used to predict potential financial distress events using structured banking indicators.

The repository includes:
- A sample banking dataset
- Reproducible Python implementations
- Multiple machine learning models
- Comparative evaluation utilities
- Clean and publication-ready source code

## Implemented Models
The following algorithms are included:

1. Logistic Regression
2. Random Forest
3. Gradient Boosting
4. HistGradientBoosting
5. Support Vector Machine (SVM)

## Repository Structure

```text
project/
│
├── data/
│   ├── bank_ews_dataset.csv
│   └── bank_ews_dataset.xlsx
│
├── src/
│   ├── common_utils.py
│   ├── run_logistic_regression.py
│   ├── run_random_forest.py
│   ├── run_gradient_boosting.py
│   ├── run_hist_gradient_boosting.py
│   ├── run_svm.py
│   └── compare_models.py
│
├── reviewed/
│   ├── reviewed_common_utils.py
│   ├── reviewed_run_logistic_regression.py
│   ├── reviewed_run_random_forest.py
│   ├── reviewed_run_gradient_boosting.py
│   ├── reviewed_run_hist_gradient_boosting.py
│   ├── reviewed_run_svm.py
│   └── reviewed_compare_models.py
│
├── requirements.txt
└── README.md
```

## Installation

### 1. Clone Repository

```bash
git clone <repository_url>
cd project
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

## Running Experiments

Example:

```bash
python reviewed/reviewed_run_random_forest.py
```

To compare all models:

```bash
python reviewed/reviewed_compare_models.py
```

## Dataset Description
The dataset contains synthetic banking indicators for demonstrating EWS methodologies.

Typical variables may include:
- Capital adequacy indicators
- Liquidity ratios
- Profitability indicators
- Asset quality measures
- Risk-related financial metrics

Target variable:
- Early warning status (binary classification)

## Reproducibility
The experiments are designed to be reproducible using:
- Fixed random seeds
- Standardized preprocessing
- Publicly available Python libraries

## Software Requirements
- Python 3.10+
- scikit-learn
- pandas
- numpy
- matplotlib
- seaborn

## Research Usage
This repository is suitable for:
- Academic demonstrations
- Banking risk analytics research
- Machine learning benchmarking
- Educational purposes

## Citation
If you use this repository in academic work, please cite it appropriately in your article, thesis, or report.

## License
This project is provided for academic and research purposes.
