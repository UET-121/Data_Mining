"""Project-wide configuration, paths, constants, and column definitions."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_RAW_DIR: Path = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR: Path = PROJECT_ROOT / "data" / "processed"
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
DOCS_DIR: Path = PROJECT_ROOT / "docs"

RAW_DATA_FILENAME: str = "diabetes_012_health_indicators_BRFSS2015.csv"
RAW_DATA_PATH: Path = DATA_RAW_DIR / RAW_DATA_FILENAME
EXPERIMENTS_CSV: Path = REPORTS_DIR / "experiments.csv"

RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2
N_SPLITS: int = 5

TARGET_COL: str = "Diabetes_012"
CLASS_IDS: tuple[int, int, int] = (0, 1, 2)
CLASS_LABELS: dict[int, str] = {
    0: "No Diabetes",
    1: "Prediabetes",
    2: "Diabetes",
}

RAW_FEATURE_COLS: list[str] = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "BMI",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "GenHlth",
    "MentHlth",
    "PhysHlth",
    "DiffWalk",
    "Sex",
    "Age",
    "Education",
    "Income",
]

BINARY_COLS: list[str] = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "DiffWalk",
    "Sex",
]

CONTINUOUS_COLS: list[str] = ["BMI", "MentHlth", "PhysHlth"]
ORDINAL_COLS: list[str] = ["GenHlth", "Age", "Education", "Income"]
ENGINEERED_COLS: list[str] = [
    "BMI_Category",
    "Age_Group",
    "CardioRiskScore",
    "LifestyleScore",
    "TotalUnhealthyDays",
]

AGE_GROUP_LABELS: dict[int, str] = {
    0: "18-39 (Young Adult)",
    1: "40-64 (Middle-Aged)",
    2: "65+ (Older Adult)",
}

BMI_CATEGORY_LABELS: dict[int, str] = {
    0: "Underweight (<18.5)",
    1: "Normal (18.5-24.9)",
    2: "Overweight (25-29.9)",
    3: "Obesity I (30-34.9)",
    4: "Obesity II (35-39.9)",
    5: "Obesity III (>=40)",
}

AGE_CODE_LABELS: dict[int, str] = {
    1: "18-24",
    2: "25-29",
    3: "30-34",
    4: "35-39",
    5: "40-44",
    6: "45-49",
    7: "50-54",
    8: "55-59",
    9: "60-64",
    10: "65-69",
    11: "70-74",
    12: "75-79",
    13: "80+",
}

GENHLTH_LABELS: dict[int, str] = {
    1: "1 - Excellent",
    2: "2 - Very Good",
    3: "3 - Good",
    4: "4 - Fair",
    5: "5 - Poor",
}

EDUCATION_LABELS: dict[int, str] = {
    1: "1 - Never attended / Kindergarten",
    2: "2 - Elementary (Grades 1-8)",
    3: "3 - Some high school (Grades 9-11)",
    4: "4 - High school graduate / GED",
    5: "5 - Some college / technical school",
    6: "6 - College graduate (4+ years)",
}

INCOME_LABELS: dict[int, str] = {
    1: "1 - < $10,000",
    2: "2 - $10,000 to < $15,000",
    3: "3 - $15,000 to < $20,000",
    4: "4 - $20,000 to < $25,000",
    5: "5 - $25,000 to < $35,000",
    6: "6 - $35,000 to < $50,000",
    7: "7 - $50,000 to < $75,000",
    8: "8 - >= $75,000",
}

MEDICAL_DISCLAIMER: str = (
    "This application is for educational and research purposes only and does not replace "
    "professional medical diagnosis."
)


def ensure_directories() -> None:
    """Create all project output directories if they do not exist."""
    for path in (
        DATA_RAW_DIR,
        DATA_PROCESSED_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        FIGURES_DIR,
        DOCS_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)
