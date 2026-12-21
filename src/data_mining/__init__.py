"""Three-Class Diabetes Prediction (BRFSS) data mining package.

Modules (v1 contracts preserved for joblib/pickle compatibility):
- ``config``: Paths, random seed, feature schemas, medical disclaimer.
- ``data``: Track A dataset loading, validation, and stratified splits.
- ``download``: Unified idempotent downloaders & manifest verifiers (Kaggle + CDC BRFSS/NHANES).
- ``brfss_raw``: Chunk-streaming multi-year CDC BRFSS harmonizer (2011-2023) & audits.
- ``nhanes``: NHANES (2017-2020 & 2021-2023) lab-validated diabetes audit & signal-ceiling CV.
- ``features``: v1 BMI clipping, engineered features, and ColumnTransformer.
- ``imbalance``: Leak-free imblearn pipelines and ``SampleWeightClassifier``.
- ``models``: Model factories, ``SoftVotingClassifier``, and Optuna tuning helpers.
- ``hierarchical``: Threshold-adjusted, hierarchical, ordinal, and OvR classifiers.
- ``evaluate``: Classification metrics, CV, nested threshold tuning, error/fairness audits.
- ``clustering``: Unsupervised clustering sweeps and ``HealthProfileClusterer``.
- ``rules``: Boolean discretization and FP-Growth / Apriori rule mining.
- ``explain``: Probability-space TreeSHAP, permutation comparison, and local waterfalls.
"""

from __future__ import annotations

from data_mining.config import MEDICAL_DISCLAIMER, RANDOM_STATE

__all__ = ["MEDICAL_DISCLAIMER", "RANDOM_STATE", "main"]


def main() -> None:
    """Entry point CLI placeholder."""
    print("Three-Class Diabetes Prediction Using BRFSS 2015 Dataset (seed=42)")
