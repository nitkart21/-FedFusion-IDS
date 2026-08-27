# FedFusion-IDS

A federated learning pipeline for network intrusion detection on the **TON_IoT** dataset, combining multi-objective feature selection, a CNN-BiLSTM-Attention local model, federated aggregation (FedAvg / Adaptive FedAvg / FedProx), and explainable AI (SHAP + LIME) evaluation.

## Pipeline

The scripts are numbered in the order they're meant to run. Each phase writes intermediate artifacts (arrays, encoders, model weights) that the next phase loads.

| Script | Phase | What it does |
|---|---|---|
| `scripts/01_data_preprocessing.py` | 1 | Loads and cleans the TON_IoT network dataset, builds a label encoding from the dataset's native attack types, scales features, and balances classes with Borderline-SMOTE. Also generates EDA figures (class distribution, feature correlation). |
| `scripts/02_feature_optimization.py` | 2 | Multi-objective feature selection using a from-scratch NSGA-II implementation (accuracy vs. feature count), with an XGBoost classifier and a SHAP-based secondary filter. |
| `scripts/03_local_model.py` | 3 | Trains a CNN-BiLSTM-Attention model per federated client (local training before aggregation). |
| `scripts/04_federated_aggregation.py` | 4 | Aggregates client models with FedAvg and Adaptive FedAvg, plus FedProx local fine-tuning rounds. |
| `scripts/05_xai_evaluation.py` | 5 | Full evaluation and explainability pass: classification metrics, SHAP and LIME attributions, and comparison against published TON_IoT baselines. |

## Requirements

See `requirements.txt`. Key dependencies: `numpy`, `pandas`, `scikit-learn`, `imbalanced-learn`, `xgboost`, `shap`, `lime`, `torch`, `matplotlib`, `seaborn`, `joblib`.

```bash
pip install -r requirements.txt
```

## Dataset

Download the TON_IoT network dataset from UNSW Sydney: https://research.unsw.edu.au/projects/toniot-datasets

Either the combined file (`train_test_network.csv`) or the separate `Train_Network.csv` / `Test_Network.csv` files are supported by the loader in Phase 1.

## Notes on paths

These scripts were developed and run in Google Colab, so file paths currently point at a Google Drive mount (e.g. `BASE = "/content/drive/MyDrive/FedFusion"`). To run locally, update the `BASE` (and related `DATA_DIR`) constant near the top of each script to a local directory instead.

## Status

This is research code developed alongside an in-progress paper; some scripts document known issues and fixes inline (e.g. label scheme changes between phases, a warm-start bug fix in Phase 4). See the docstring at the top of each script for phase-specific notes and caveats.
