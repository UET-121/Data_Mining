"""Plain-language content model: questions, steps, labels, presets, and class metadata.

All user-facing wording lives here so the views stay small and the copy stays consistent.
Feature codes and value encodings mirror the BRFSS 2015 dataset used to train the model and
must not be changed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from data_mining.config import (
    AGE_CODE_LABELS,
    BMI_CATEGORY_LABELS,
    EDUCATION_LABELS,
    INCOME_LABELS,
    RAW_FEATURE_COLS,
)

APP_NAME = "GlucoLens"
APP_TAGLINE = "Diabetes Risk Explorer"
DISCLAIMER = (
    "This application is for educational and research purposes only. "
    "It does not replace professional medical diagnosis."
)

BMI_MIN = 12.0
BMI_MAX = 98.0
BMI_MODEL_CAP = 70.0


def _strip_code(label: str) -> str:
    """Turn '3 - Some high school' into 'Some high school'."""
    return label.split(" - ", 1)[1] if " - " in label else label


YES_NO = {1: "Yes", 0: "No"}
SEX_LABELS = {0: "Female", 1: "Male"}
GENHLTH_PLAIN = {1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor"}
AGE_PLAIN = {
    k: (f"{v} years" if k < 13 else "80 years or older") for k, v in AGE_CODE_LABELS.items()
}
EDUCATION_PLAIN = {k: _strip_code(v) for k, v in EDUCATION_LABELS.items()}
INCOME_PLAIN = {k: _strip_code(v) for k, v in INCOME_LABELS.items()}
BMI_CATEGORY_PLAIN = {k: v.split(" (")[0] for k, v in BMI_CATEGORY_LABELS.items()}
AGE_GROUP_PLAIN = {0: "18–39 years", 1: "40–64 years", 2: "65 years or older"}


@dataclass(frozen=True)
class Question:
    """A single assessment question mapped to one BRFSS feature column."""

    col: str
    label: str
    short: str
    kind: str  # "yesno" | "choice" | "select" | "bmi" | "days"
    help: str | None = None
    options: dict[int, str] = field(default_factory=dict)


QUESTIONS: dict[str, Question] = {
    "Age": Question(
        "Age",
        "What is your age group?",
        "Age group",
        "select",
        "The survey records age in 5-year groups.",
        AGE_PLAIN,
    ),
    "Sex": Question(
        "Sex",
        "What is your sex?",
        "Sex",
        "choice",
        "Recorded as female or male in the original CDC survey.",
        SEX_LABELS,
    ),
    "Education": Question(
        "Education",
        "What is the highest level of school you completed?",
        "Education",
        "select",
        None,
        EDUCATION_PLAIN,
    ),
    "Income": Question(
        "Income",
        "What is your yearly household income?",
        "Household income",
        "select",
        "Annual household income from all sources, in US dollars (2015 survey scale).",
        INCOME_PLAIN,
    ),
    "BMI": Question(
        "BMI",
        "Body Mass Index (BMI)",
        "BMI",
        "bmi",
        "BMI is your weight relative to your height (kg/m²). "
        "If you don't know it, calculate it from your height and weight.",
    ),
    "HighBP": Question(
        "HighBP",
        "Has a doctor or health professional ever told you that you have high blood pressure?",
        "High blood pressure",
        "yesno",
        "Also called hypertension.",
        YES_NO,
    ),
    "HighChol": Question(
        "HighChol",
        "Has a doctor or health professional ever told you that you have high cholesterol?",
        "High cholesterol",
        "yesno",
        "Cholesterol is a fatty substance in the blood measured by a blood test.",
        YES_NO,
    ),
    "CholCheck": Question(
        "CholCheck",
        "Have you had your cholesterol checked in the past 5 years?",
        "Cholesterol check (5 yrs)",
        "yesno",
        "A routine blood test that measures cholesterol and other fats in your blood.",
        YES_NO,
    ),
    "Stroke": Question(
        "Stroke",
        "Have you ever been told you had a stroke?",
        "Previous stroke",
        "yesno",
        None,
        YES_NO,
    ),
    "HeartDiseaseorAttack": Question(
        "HeartDiseaseorAttack",
        "Have you ever had coronary heart disease or a heart attack?",
        "Heart disease or attack",
        "yesno",
        "Coronary heart disease is a narrowing of the blood vessels that supply the heart.",
        YES_NO,
    ),
    "Smoker": Question(
        "Smoker",
        "Have you smoked at least 100 cigarettes in your entire life?",
        "Smoked 100+ cigarettes",
        "yesno",
        "100 cigarettes is about 5 packs.",
        YES_NO,
    ),
    "PhysActivity": Question(
        "PhysActivity",
        "In the past 30 days, did you do any physical activity or exercise "
        "outside of your regular job?",
        "Physical activity (30 days)",
        "yesno",
        "For example walking, running, cycling, gardening, or sports.",
        YES_NO,
    ),
    "Fruits": Question(
        "Fruits",
        "Do you usually eat fruit at least once a day?",
        "Fruit daily",
        "yesno",
        None,
        YES_NO,
    ),
    "Veggies": Question(
        "Veggies",
        "Do you usually eat vegetables at least once a day?",
        "Vegetables daily",
        "yesno",
        None,
        YES_NO,
    ),
    "HvyAlcoholConsump": Question(
        "HvyAlcoholConsump",
        "Do you drink alcohol heavily?",
        "Heavy alcohol use",
        "yesno",
        "Heavy drinking means more than 14 drinks per week for men, "
        "or more than 7 drinks per week for women.",
        YES_NO,
    ),
    "GenHlth": Question(
        "GenHlth",
        "In general, how would you rate your health?",
        "General health",
        "choice",
        "Your own overall sense of how healthy you feel day to day, from Excellent to Poor.",
        GENHLTH_PLAIN,
    ),
    "MentHlth": Question(
        "MentHlth",
        "In the past 30 days, on how many days was your mental health not good?",
        "Poor mental health days",
        "days",
        "Include stress, depression, and problems with emotions. Enter 0 if none.",
    ),
    "PhysHlth": Question(
        "PhysHlth",
        "In the past 30 days, on how many days was your physical health not good?",
        "Poor physical health days",
        "days",
        "Include physical illness and injury. Enter 0 if none.",
    ),
    "DiffWalk": Question(
        "DiffWalk",
        "Do you have serious difficulty walking or climbing stairs?",
        "Difficulty walking",
        "yesno",
        "Mobility limits can affect daily physical activity and are strongly linked to overall metabolic health.",
        YES_NO,
    ),
    "AnyHealthcare": Question(
        "AnyHealthcare",
        "Do you have any kind of health care coverage?",
        "Health care coverage",
        "yesno",
        "Includes health insurance, prepaid plans, or government plans such as Medicare.",
        YES_NO,
    ),
    "NoDocbcCost": Question(
        "NoDocbcCost",
        "In the past 12 months, was there a time you needed to see a doctor "
        "but could not because of cost?",
        "Skipped doctor due to cost",
        "yesno",
        "Helps reflect financial barriers to routine screening or preventive care.",
        YES_NO,
    ),
}

assert set(QUESTIONS) == set(RAW_FEATURE_COLS), "Every model feature needs exactly one question."


@dataclass(frozen=True)
class Step:
    """A group of related questions shown together in the multi-step form."""

    key: str
    title: str
    description: str
    icon: str
    cols: tuple[str, ...]


STEPS: tuple[Step, ...] = (
    Step(
        "personal",
        "Personal Information",
        "A few background questions. Survey patterns show these correlate with diabetes prevalence.",
        ":material/person:",
        ("Age", "Sex", "Education", "Income"),
    ),
    Step(
        "body",
        "Body Measurements",
        "Enter your BMI directly, or calculate it from your height and weight below.",
        ":material/straighten:",
        ("BMI",),
    ),
    Step(
        "medical",
        "Medical History",
        "Conditions a doctor or health professional has told you about.",
        ":material/medical_information:",
        ("HighBP", "HighChol", "CholCheck", "Stroke", "HeartDiseaseorAttack"),
    ),
    Step(
        "lifestyle",
        "Lifestyle",
        "Everyday habits. Answer for what is usual for you.",
        ":material/directions_walk:",
        ("Smoker", "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump"),
    ),
    Step(
        "general",
        "General Health",
        "How you have been feeling physically and mentally over the past month.",
        ":material/favorite:",
        ("GenHlth", "MentHlth", "PhysHlth", "DiffWalk"),
    ),
    Step(
        "access",
        "Healthcare Access",
        "Coverage and affordability for visiting a doctor when needed.",
        ":material/local_hospital:",
        ("AnyHealthcare", "NoDocbcCost"),
    ),
)

REVIEW_STEP_INDEX = len(STEPS)
STEP_TITLES: tuple[str, ...] = (*(s.title for s in STEPS), "Review & Submit")


@dataclass(frozen=True)
class ClassMeta:
    """Presentation metadata for one of the three model output classes."""

    label: str
    tone: str  # success | warning | danger
    color: str
    soft: str
    icon: str  # material icon for native widgets
    summary: str
    meaning: str
    next_steps: tuple[str, ...]


CLASS_META: dict[int, ClassMeta] = {
    0: ClassMeta(
        "No Diabetes",
        "success",
        "#15803D",
        "#ECFDF3",
        ":material/check_circle:",
        "Your answers most closely match survey respondents who did not report diabetes.",
        "People in this category reported neither diabetes nor prediabetes in the survey.",
        (
            (
                "Keep up regular check-ups. Routine blood tests are the only way to know your "
                "blood sugar level."
            ),
            (
                "If you have risk factors such as a family history of diabetes, ask a healthcare "
                "professional whether screening is right for you."
            ),
            "Habits like regular activity and a balanced diet support long-term metabolic health.",
        ),
    ),
    1: ClassMeta(
        "Prediabetes",
        "warning",
        "#92400E",
        "#FFF7E6",
        ":material/error:",
        "Your answers share patterns with survey respondents who reported prediabetes.",
        "Prediabetes means blood sugar is higher than normal but not high enough for a "
        "diabetes diagnosis. It is often reversible.",
        (
            (
                "Consider asking a healthcare professional about a blood sugar test, such as an "
                "HbA1c or fasting glucose test."
            ),
            (
                "This category is the hardest for the model to recognise, so treat it as a prompt "
                "for a conversation, not a conclusion."
            ),
            (
                "Lifestyle changes such as more activity and weight management are known to help "
                "many people with prediabetes."
            ),
        ),
    ),
    2: ClassMeta(
        "Diabetes",
        "danger",
        "#B42318",
        "#FEF3F2",
        ":material/warning:",
        "Your answers share patterns with survey respondents who reported a diabetes diagnosis.",
        "Diabetes is a long-term condition affecting how the body uses blood sugar. "
        "It can only be confirmed by a blood test ordered by a clinician.",
        (
            (
                "Consider booking an appointment with a healthcare professional to discuss "
                "blood sugar testing."
            ),
            "If you already have a diagnosis, keep following the plan agreed with your care team.",
            (
                "This result reflects similarity to survey answers, not a measurement of your "
                "blood sugar."
            ),
        ),
    ),
}

# Plain-language names for the 26 model input features (21 raw + 5 engineered).
FEATURE_NAMES: dict[str, str] = {
    "BMI": "BMI",
    "MentHlth": "Poor mental health days",
    "PhysHlth": "Poor physical health days",
    "GenHlth": "General health rating",
    "Age": "Age group",
    "Education": "Education",
    "Income": "Household income",
    "BMI_Category": "BMI category",
    "Age_Group": "Life stage",
    "CardioRiskScore": "Heart & blood vessel risk score",
    "LifestyleScore": "Healthy lifestyle score",
    "TotalUnhealthyDays": "Total unwell days",
    "HighBP": "High blood pressure",
    "HighChol": "High cholesterol",
    "CholCheck": "Cholesterol check (5 yrs)",
    "Smoker": "Smoking history",
    "Stroke": "Previous stroke",
    "HeartDiseaseorAttack": "Heart disease or attack",
    "PhysActivity": "Physical activity",
    "Fruits": "Daily fruit",
    "Veggies": "Daily vegetables",
    "HvyAlcoholConsump": "Heavy alcohol use",
    "AnyHealthcare": "Health care coverage",
    "NoDocbcCost": "Skipped doctor due to cost",
    "DiffWalk": "Difficulty walking",
    "Sex": "Sex",
}

FEATURE_HELP: dict[str, str] = {
    "CardioRiskScore": "Count of: high blood pressure, high cholesterol, heart disease, stroke.",
    "LifestyleScore": "Count of: activity, daily fruit, daily vegetables, non-smoker, "
    "no heavy drinking.",
    "TotalUnhealthyDays": "Poor physical plus poor mental health days in the past 30 days.",
    "BMI_Category": "World Health Organization BMI category.",
    "Age_Group": "Age grouped into three life stages.",
}


def format_feature_value(col: str, value: float | None) -> str:
    """Render a model feature value in plain language."""
    if value is None:
        return "Not answered"
    v = float(value)
    iv = round(v)
    if col in QUESTIONS and QUESTIONS[col].kind == "yesno":
        return YES_NO.get(iv, str(iv))
    if col == "Sex":
        return SEX_LABELS.get(iv, str(iv))
    if col == "Age":
        return AGE_PLAIN.get(iv, str(iv))
    if col == "GenHlth":
        return GENHLTH_PLAIN.get(iv, str(iv))
    if col == "Education":
        return EDUCATION_PLAIN.get(iv, str(iv))
    if col == "Income":
        return INCOME_PLAIN.get(iv, str(iv))
    if col == "BMI":
        return f"{v:.1f}"
    if col in ("MentHlth", "PhysHlth", "TotalUnhealthyDays"):
        return f"{iv} day" + ("" if iv == 1 else "s")
    if col == "BMI_Category":
        return BMI_CATEGORY_PLAIN.get(iv, str(iv))
    if col == "Age_Group":
        return AGE_GROUP_PLAIN.get(iv, str(iv))
    if col == "CardioRiskScore":
        return f"{iv} of 4"
    if col == "LifestyleScore":
        return f"{iv} of 5"
    return f"{v:g}"


def bmi_category(bmi: float) -> str:
    """WHO adult BMI category label (same cut-offs as the model's feature engineering)."""
    if bmi < 18.5:
        return "Underweight"
    if bmi < 25:
        return "Normal weight"
    if bmi < 30:
        return "Overweight"
    if bmi < 35:
        return "Obesity class I"
    if bmi < 40:
        return "Obesity class II"
    return "Obesity class III"


# Fictional example profiles so first-time users can explore without entering personal data.
EXAMPLE_PROFILES: dict[str, dict[str, int | float]] = {
    "Active younger adult": {
        "HighBP": 0,
        "HighChol": 0,
        "CholCheck": 1,
        "BMI": 23.0,
        "Smoker": 0,
        "Stroke": 0,
        "HeartDiseaseorAttack": 0,
        "PhysActivity": 1,
        "Fruits": 1,
        "Veggies": 1,
        "HvyAlcoholConsump": 0,
        "AnyHealthcare": 1,
        "NoDocbcCost": 0,
        "GenHlth": 2,
        "MentHlth": 1,
        "PhysHlth": 0,
        "DiffWalk": 0,
        "Sex": 0,
        "Age": 4,
        "Education": 6,
        "Income": 8,
    },
    "Middle-aged, some risk factors": {
        "HighBP": 0,
        "HighChol": 1,
        "CholCheck": 1,
        "BMI": 33.0,
        "Smoker": 0,
        "Stroke": 0,
        "HeartDiseaseorAttack": 0,
        "PhysActivity": 1,
        "Fruits": 1,
        "Veggies": 1,
        "HvyAlcoholConsump": 0,
        "AnyHealthcare": 1,
        "NoDocbcCost": 1,
        "GenHlth": 4,
        "MentHlth": 12,
        "PhysHlth": 10,
        "DiffWalk": 1,
        "Sex": 0,
        "Age": 8,
        "Education": 4,
        "Income": 4,
    },
    "Older adult, several conditions": {
        "HighBP": 1,
        "HighChol": 1,
        "CholCheck": 1,
        "BMI": 36.0,
        "Smoker": 1,
        "Stroke": 0,
        "HeartDiseaseorAttack": 1,
        "PhysActivity": 0,
        "Fruits": 0,
        "Veggies": 1,
        "HvyAlcoholConsump": 0,
        "AnyHealthcare": 1,
        "NoDocbcCost": 0,
        "GenHlth": 4,
        "MentHlth": 5,
        "PhysHlth": 15,
        "DiffWalk": 1,
        "Sex": 1,
        "Age": 10,
        "Education": 4,
        "Income": 4,
    },
}

for _name, _profile in EXAMPLE_PROFILES.items():
    assert set(_profile) == set(RAW_FEATURE_COLS), f"Example '{_name}' is incomplete."
