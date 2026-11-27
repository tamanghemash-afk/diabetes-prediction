"""Supabase storage for prediction records."""

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from supabase import Client, create_client

PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env")

TABLE_NAME = "prediction_records"


def is_configured():
    url = os.getenv("SUPABASE_URL", "").strip()
    key = (os.getenv("SUPABASE_SECRET_KEY") or os.getenv("SUPABASE_SERVICE_ROLE_KEY") or "").strip()
    return bool(
        url.startswith("https://")
        and ".supabase.co" in url
        and "your-project-ref" not in url.lower()
        and key
        and "your_secret_key" not in key.lower()
    )


@lru_cache(maxsize=1)
def get_client() -> Client:
    url = os.getenv("SUPABASE_URL", "").strip()
    key = (os.getenv("SUPABASE_SECRET_KEY") or os.getenv("SUPABASE_SERVICE_ROLE_KEY") or "").strip()
    if not is_configured():
        raise RuntimeError(
            "Supabase is not configured. Add your real Project URL and secret key to .env."
        )
    return create_client(url, key)


def save_prediction(features, prediction, label, probability):
    record = {
        "pregnancies": features["Pregnancies"],
        "glucose": features["Glucose"],
        "blood_pressure": features["BloodPressure"],
        "skin_thickness": features["SkinThickness"],
        "insulin": features["Insulin"],
        "bmi": features["BMI"],
        "diabetes_pedigree_function": features["DiabetesPedigreeFunction"],
        "age": features["Age"],
        "prediction": prediction,
        "label": label,
        "probability": probability,
    }
    response = get_client().table(TABLE_NAME).insert(record).select("id, created_at").execute()
    if not response.data:
        raise RuntimeError("Supabase did not return the saved prediction record.")
    return response.data[0]
