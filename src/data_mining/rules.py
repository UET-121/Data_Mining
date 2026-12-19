"""Discretization and association rule mining (FP-Growth & Apriori) for BRFSS 2015."""

from __future__ import annotations

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth

from data_mining.config import RAW_FEATURE_COLS

RULE_OUTPUT_COLUMNS: list[str] = [
    "antecedents_str",
    "consequent_str",
    "antecedent_len",
    "antecedent_support",
    "consequent_support",
    "support",
    "confidence",
    "lift",
    "leverage",
    "conviction",
]


def discretize_for_rules(
    X_df: pd.DataFrame,
    y_series: pd.Series | np.ndarray | None = None,
) -> pd.DataFrame:
    """Discretize BRFSS 2015 features (and optional target) into strictly boolean item columns.

    Implements PLAN.md §5.6 clinical and demographic discretization for mlxtend.
    """
    missing = [col for col in RAW_FEATURE_COLS if col not in X_df.columns]
    if missing:
        raise ValueError(f"Missing required columns for discretization: {missing}")

    bmi = np.clip(X_df["BMI"].to_numpy(dtype=np.float64), 12.0, 70.0)
    age = X_df["Age"].to_numpy(dtype=np.int64)
    genhlth = X_df["GenHlth"].to_numpy(dtype=np.int64)
    ment = X_df["MentHlth"].to_numpy(dtype=np.int64)
    phys = X_df["PhysHlth"].to_numpy(dtype=np.int64)
    income = X_df["Income"].to_numpy(dtype=np.int64)
    edu = X_df["Education"].to_numpy(dtype=np.int64)

    items: dict[str, np.ndarray] = {
        # BMI (WHO categories)
        "BMI_Underweight": bmi < 18.5,
        "BMI_Normal": (bmi >= 18.5) & (bmi < 25.0),
        "BMI_Overweight": (bmi >= 25.0) & (bmi < 30.0),
        "BMI_Obese_I": (bmi >= 30.0) & (bmi < 35.0),
        "BMI_Obese_II": (bmi >= 35.0) & (bmi < 40.0),
        "BMI_Obese_III": bmi >= 40.0,
        # Age life-stage tiers
        "Age_Young_18_39": age <= 4,
        "Age_Middle_40_64": (age >= 5) & (age <= 9),
        "Age_Senior_65plus": age >= 10,
        # Self-rated general health
        "GenHlth_Good": genhlth <= 2,
        "GenHlth_Fair": genhlth == 3,
        "GenHlth_Poor": genhlth >= 4,
        # Mental health days (past 30 days)
        "MentHlth_0d": ment == 0,
        "MentHlth_1_13d": (ment >= 1) & (ment <= 13),
        "MentHlth_14plus": ment >= 14,
        # Physical health days (past 30 days)
        "PhysHlth_0d": phys == 0,
        "PhysHlth_1_13d": (phys >= 1) & (phys <= 13),
        "PhysHlth_14plus": phys >= 14,
        # Socioeconomic tiers
        "Income_Low": income <= 3,
        "Income_Mid": (income >= 4) & (income <= 6),
        "Income_High": income >= 7,
        "Edu_HighSchoolOrLess": edu <= 4,
        "Edu_College": edu >= 5,
        # Binary clinical & lifestyle risk indicators
        "HighBP=1": X_df["HighBP"].to_numpy(dtype=np.int64) == 1,
        "HighChol=1": X_df["HighChol"].to_numpy(dtype=np.int64) == 1,
        "Smoker=1": X_df["Smoker"].to_numpy(dtype=np.int64) == 1,
        "Stroke=1": X_df["Stroke"].to_numpy(dtype=np.int64) == 1,
        "HeartDisease=1": X_df["HeartDiseaseorAttack"].to_numpy(dtype=np.int64) == 1,
        "NoPhysActivity": X_df["PhysActivity"].to_numpy(dtype=np.int64) == 0,
        "NoFruits": X_df["Fruits"].to_numpy(dtype=np.int64) == 0,
        "NoVeggies": X_df["Veggies"].to_numpy(dtype=np.int64) == 0,
        "HvyAlcohol=1": X_df["HvyAlcoholConsump"].to_numpy(dtype=np.int64) == 1,
        "DiffWalk=1": X_df["DiffWalk"].to_numpy(dtype=np.int64) == 1,
        "NoHealthcare": X_df["AnyHealthcare"].to_numpy(dtype=np.int64) == 0,
        "NoDocbcCost=1": X_df["NoDocbcCost"].to_numpy(dtype=np.int64) == 1,
        "Male": X_df["Sex"].to_numpy(dtype=np.int64) == 1,
        "Female": X_df["Sex"].to_numpy(dtype=np.int64) == 0,
    }

    if y_series is not None:
        y_arr = np.asarray(y_series, dtype=np.int64)
        if len(y_arr) != len(X_df):
            raise ValueError(
                f"Length mismatch between X_df ({len(X_df)}) and y_series ({len(y_arr)})."
            )
        items["Diabetes=0"] = y_arr == 0
        items["Diabetes=1"] = y_arr == 1
        items["Diabetes=2"] = y_arr == 2

    tx_df = pd.DataFrame(items, index=X_df.index)
    return tx_df.astype(bool)


def _validate_boolean_transactions(tx_df: pd.DataFrame, target_item: str) -> None:
    """Validate that transaction DataFrame is non-empty, strictly bool, and has target_item."""
    if not isinstance(tx_df, pd.DataFrame):
        raise TypeError(f"Expected pd.DataFrame, got {type(tx_df).__name__}.")
    if tx_df.empty:
        raise ValueError("Transaction DataFrame is empty.")
    non_bool = [col for col, dtype in tx_df.dtypes.items() if not pd.api.types.is_bool_dtype(dtype)]
    if non_bool:
        raise TypeError(
            f"mlxtend requires strictly bool columns (dtype=bool); non-bool columns: {non_bool}"
        )
    if target_item not in tx_df.columns:
        raise ValueError(f"Target item '{target_item}' not found in transaction columns.")


def mine_association_rules(
    tx_df: pd.DataFrame,
    target_item: str,
    algorithm: str = "fpgrowth",
    min_support: float = 0.02,
    min_confidence: float = 0.20,
    min_lift: float = 1.1,
    max_len: int = 4,
) -> pd.DataFrame:
    """Mine association rules with single-item consequent == target_item using FP-Growth or Apriori."""
    _validate_boolean_transactions(tx_df, target_item)

    algo = algorithm.strip().lower()
    if algo == "fpgrowth":
        freq_itemsets = fpgrowth(
            tx_df,
            min_support=min_support,
            use_colnames=True,
            max_len=max_len,
        )
    elif algo == "apriori":
        freq_itemsets = apriori(
            tx_df,
            min_support=min_support,
            use_colnames=True,
            max_len=max_len,
        )
    else:
        raise ValueError(f"Unsupported algorithm '{algorithm}'. Expected 'fpgrowth' or 'apriori'.")

    if freq_itemsets.empty:
        return pd.DataFrame(columns=RULE_OUTPUT_COLUMNS)

    raw_rules = association_rules(
        freq_itemsets,
        num_itemsets=len(tx_df),
        metric="confidence",
        min_threshold=min_confidence,
    )
    if raw_rules.empty:
        return pd.DataFrame(columns=RULE_OUTPUT_COLUMNS)

    target_set = frozenset({target_item})
    filtered = raw_rules[
        (raw_rules["consequents"] == target_set) & (raw_rules["lift"] >= min_lift)
    ].copy()
    if filtered.empty:
        return pd.DataFrame(columns=RULE_OUTPUT_COLUMNS)

    filtered["antecedents_str"] = filtered["antecedents"].apply(
        lambda items: " & ".join(sorted(str(item) for item in items))
    )
    filtered["consequent_str"] = target_item
    filtered["antecedent_len"] = filtered["antecedents"].apply(len).astype(int)
    filtered = filtered.rename(
        columns={
            "antecedent support": "antecedent_support",
            "consequent support": "consequent_support",
        }
    )

    out = filtered[RULE_OUTPUT_COLUMNS].sort_values(
        by=["lift", "confidence", "support"],
        ascending=[False, False, False],
    )
    return out.reset_index(drop=True)
