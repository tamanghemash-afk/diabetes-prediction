from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
random_state = 42
DATA_PATH = BASE_DIR / "diabetes.csv"
MODEL_PATH = BASE_DIR / "pkl" / "diabetes_model.pkl"
OUTPUT_DIR = BASE_DIR / "outcomes"
COLUMN_NAMES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
    "BMI", "DiabetesPedigreeFunction", "Age", "Outcome",
]
FEATURES = COLUMN_NAMES[:-1]
ZERO_AS_MISSING_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
