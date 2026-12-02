# TrafficGuard | Great Britain Road Collision Analytics

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas) ![Plotly](https://img.shields.io/badge/Plotly-3F4F75?logo=plotly) ![License](https://img.shields.io/badge/License-MIT-blue)

An interactive data analytics and machine learning portfolio project exploring police-reported personal injury road collisions in Great Britain using Department for Transport (DfT) STATS19 data for 2025.

## Project overview

This project adapts an existing traffic analytics application to a real-world British road collision dataset. The adapted workflow covers data preprocessing, exploratory data analysis, feature engineering, classification, model comparison and interactive visualisation.

The objective is to estimate collision severity conditional on a reported injury collision occurring, rather than predict whether a collision will occur.

## Dataset

- Source: [Department for Transport — Road safety open data](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data)
- Geography: Great Britain
- Year: 2025
- Cleaned records: 101,525
- Target: collision severity (Fatal, Serious, Slight)

| Severity | Records | Share |
|---|---:|---:|
| Slight | 74,881 | 73.76% |
| Serious | 25,191 | 24.81% |
| Fatal | 1,453 | 1.43% |

## Data processing and feature engineering

The preprocessing script converts the source collision data into a model-ready dataset. The model uses 13 features:

- Road and environment: speed limit, road type, weather conditions, light conditions, road surface conditions, urban/rural area and junction detail.
- Temporal: day of week, hour and month.
- Engineered indicators: weekend, rush hour and night.

Missing feature values are handled using a most-frequent imputer within the model pipeline. The target is kept separate from the input features.

## Application features

| Page | Function |
|---|---|
| Dashboard | Dataset KPIs, severity distribution and hourly collision trends |
| Data Cleaning Lab | Interactive data preprocessing interface |
| Predict Severity | User-defined road and environmental conditions with model severity scores |
| Model Analytics | Model comparison, confusion matrix, per-class metrics, feature importance and limitations |
| Data Explorer | Interactive exploration of collision records |

## Model development

The project compares class-weighted Random Forest configurations, an unweighted Random Forest, Logistic Regression and a majority-class baseline. The selected Random Forest prioritises macro F1 over overall accuracy to account for class imbalance.

The original UK Random Forest configuration uses 100 trees, maximum depth of 15, minimum leaf size of 5, balanced class weights and random seed 42.

### Model comparison

| Model | Accuracy | Balanced accuracy | Macro F1 |
|---|---:|---:|---:|
| Random Forest Original | 59.34% | 40.59% | 0.3623 |
| Random Forest Alternative | 57.43% | 40.37% | 0.3612 |
| Logistic Regression | 45.01% | 46.05% | 0.3101 |
| Random Forest Unweighted | 73.71% | 33.38% | 0.2848 |
| Majority-class baseline | 73.76% | 33.33% | 0.2830 |

These are recorded model-selection results. The comparison protocol has not been independently verified; the results should not be confused with the final saved model's evaluation below.

### Final saved model evaluation

| Metric | Result |
|---|---:|
| Accuracy | 58.04% |
| Balanced accuracy | 41.83% |
| Macro F1 | 0.3579 |
| Training records | 81,220 |
| Test records | 20,305 |

The evaluation uses a stratified random split. The majority-class baseline achieves higher overall accuracy, illustrating why accuracy alone is insufficient for imbalanced classification.

| Severity | Precision | Recall | F1 |
|---|---:|---:|---:|
| Fatal | 4.07% | 29.90% | 0.0717 |
| Serious | 28.30% | 26.36% | 0.2729 |
| Slight | 76.95% | 69.24% | 0.7289 |

The model has substantial limitations in identifying severe collisions. The most important features according to the Random Forest's impurity-based importance are month, hour and speed limit. These rankings do not establish causality.

## Project structure

```text
traffic_accident_prediction/
├── app_uk.py                    # Great Britain Streamlit application
├── data_preprocessing.py        # STATS19 preprocessing
├── uk_model_trainer.py          # UK Random Forest training
├── uk_model_comparison.py       # Model comparison and selection
├── requirements.txt
├── README.md
├── LICENSE
├── .streamlit/
│   └── config.toml
├── data/
│   ├── uk_collisions_2025.csv
│   └── uk_accidents_cleaned.csv
└── models/
    ├── uk_rf_model.pkl
    ├── uk_model_meta.json
    ├── uk_best_model.pkl
    ├── uk_best_model_meta.json
    └── uk_model_comparison.csv
```

The repository may also contain legacy scripts and model files from the original application. The Great Britain entry point is `app_uk.py`.

## Installation and usage

From the repository root, create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

If the required data and trained model files are present, launch the application:

```bash
python -m streamlit run app_uk.py
```

To rebuild the UK data and models, obtain the corresponding 2025 collision CSV from DfT, save it as `data/uk_collisions_2025.csv`, then run:

```bash
python data_preprocessing.py
python uk_model_trainer.py
python uk_model_comparison.py
python -m streamlit run app_uk.py
```

Open http://localhost:8501 in your browser.

## Limitations and future work

- The dataset covers reported personal injury collisions, not all journeys or all collisions.
- Model scores are not calibrated real-world probabilities.
- Minority-class precision and recall remain low.
- Temporal and external validation have not been performed.
- Future work could include multi-year data, temporal validation, alternative categorical encodings, improved class-imbalance methods and probability calibration.

This application is a research and educational demonstration, not an operational road safety decision tool.

## Credits and licence

The original TrafficGuard application was created by Preetham Jain M and released under the MIT License (Copyright (c) 2026 Preetham Jain M).

The Great Britain adaptation focuses on STATS19 data integration, preprocessing, feature engineering, UK model training and comparison, and updated analytical dashboards and evaluation reporting.

See [LICENSE](LICENSE) for the original software licence and copyright notice. The source dataset is subject to its own published terms.
