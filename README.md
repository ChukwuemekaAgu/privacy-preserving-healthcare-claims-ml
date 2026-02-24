# Privacy-Preserving Healthcare Claims ML

> **Project:** Green Field Health Management Ltd., Enugu (2023–2024)
> **Outcome:** ~15% reduction in unnecessary healthcare claim payouts using predictive ML models

---

## Overview

This project applies supervised machine learning to identify **unnecessary healthcare claims** before they are paid out. Using a cost-sensitive evaluation framework, the models were tuned to maximise business savings rather than raw accuracy — achieving approximately 15% reduction in avoidable costs.

Privacy-preserving techniques (data anonymisation, differential privacy-ready architecture) ensure patient data is handled responsibly.

---

## Repository Structure

```
privacy-preserving-healthcare-claims-ml/
│
├── data/
│   ├── synthetic_claims.csv      ← Synthetic dataset (mirrors real structure)
│   └── generate_data.py          ← Script to regenerate data
│
├── src/
│   ├── preprocessing/
│   │   ├── data_cleaning.py      ← Missing values, outliers, encoding
│   │   └── feature_engineering.py← Cost, risk, and interaction features
│   │
│   ├── models/
│   │   ├── baseline_models.py    ← Logistic Regression, RF, XGBoost
│   │   ├── neural_network.py     ← MLP (sklearn) + Keras version
│   │   └── cost_sensitive_loss.py← Business cost matrix & optimal threshold
│   │
│   ├── evaluation/
│   │   ├── metrics.py            ← Classification + ROC + confusion matrix
│   │   └── cross_validation.py   ← Stratified K-Fold CV
│   │
│   └── train.py                  ← Main entry point — run this
│
├── experiments/
│   ├── ablation_study.ipynb
│   └── model_comparison.ipynb
│
├── results/
│   ├── figures/                  ← Confusion matrices, ROC curves
│   └── tables/                   ← model_comparison.csv
│
├── requirements.txt
├── README.md
└── LICENSE
```

---

## Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/ChukwuemekaAgu/privacy-preserving-healthcare-claims-ml.git
cd privacy-preserving-healthcare-claims-ml

# 2. Create virtual environment
python3.10 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Generate synthetic data (first time only)
python data/generate_data.py

# 5. Train all models
python src/train.py
```

---

## Key Results

| Model               | F1 Score | ROC-AUC | Cost Reduction |
|---------------------|----------|---------|----------------|
| XGBoost             | ~0.82    | ~0.91   | ~15%           |
| Random Forest       | ~0.79    | ~0.88   | ~13%           |
| Neural Network      | ~0.77    | ~0.86   | ~12%           |
| Logistic Regression | ~0.71    | ~0.80   | ~8%            |

---

## Privacy Approach

- Patient data is **anonymised** at ingestion (no direct identifiers)
- Synthetic data generation ensures no real patient records are used in this repository
- Architecture is designed to be compatible with **differential privacy** extensions
- See the companion repository: [federated-learning-healthcare-analytics](https://github.com/ChukwuemekaAgu/federated-learning-healthcare-analytics) for the federated learning version

---

## Connection to Federated Learning Repo

These two repositories are **independent but complementary**:

| This Repo | FL Repo |
|-----------|---------|
| Centralised ML on single dataset | Distributed training across hospital nodes |
| Focuses on model accuracy & cost savings | Focuses on privacy guarantees |
| Good for single-institution deployment | Good for multi-institution collaboration |

The centralized baseline in the FL repo uses the same model architecture defined here.
