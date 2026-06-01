# Reservoir MORL Trust Framework

This repository contains the code, trained models, and datasets used in the study:

**Transformer-Based Multi-Objective Reinforcement Learning for Trust-Aware Reservoir Operation**

## Repository Structure

* `code/` : Training scripts for the preference-conditioned MORL framework and trust surrogate model.
* `data/` : Input inflow data and trust training dataset.
* `models/` : Pre-trained damage prediction transformer and trained trust surrogate model.
* `scalers/` : Input/output normalization scalers.
* `outputs/` : Training outputs and generated results.

## Main Scripts

### Train Trust Surrogate

```bash
python code/train_trust_surrogate.py
```

### Train Preference-Conditioned MORL

```bash
python code/train_morl.py
```

## Requirements

* Python 3.9
* PyTorch
* Gymnasium
* CatBoost
* NumPy
* Pandas
* SciPy
* Scikit-learn
* Joblib

## Data Availability

All datasets and trained models required to reproduce the experiments are included in this repository.
