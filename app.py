import pickle
import logging
from typing import Annotated
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

from config import FEATURES, MODEL_PATH
from data import validate_features
from database import is_configured, save_prediction

PROJECT_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = PROJECT_DIR / "frontend"

app = FastAPI(
    title="Diabetes Prediction API",
    description="Backend API for the existing diabetes prediction model.",
    version="1.0.0",
)

app.mount("/assets", StaticFiles(directory=FRONTEND_DIR / "assets"), name="assets")

logger = logging.getLogger(__name__)
model = None
try:
    with MODEL_PATH.open("rb") as f:
        model = pickle.load(f)
except Exception:
    logger.exception("Could not load the existing model from %s", MODEL_PATH)


class PatientInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    Pregnancies: Annotated[float, Field(ge=0)]
    Glucose: Annotated[float, Field(ge=0)]
    BloodPressure: Annotated[float, Field(ge=0)]
    SkinThickness: Annotated[float, Field(ge=0)]
    Insulin: Annotated[float, Field(ge=0)]
    BMI: Annotated[float, Field(ge=0)]
    DiabetesPedigreeFunction: Annotated[float, Field(gt=0)]
    Age: Annotated[float, Field(ge=21)]

    @field_validator("Pregnancies", "Age", mode="before")
    @classmethod
    def require_whole_number_inputs(cls, value):
        if isinstance(value, bool):
            raise ValueError("must be a whole number")
        return value

    @field_validator(*FEATURES, mode="before")
    @classmethod
    def reject_boolean_inputs(cls, value):
        if isinstance(value, bool):
            raise ValueError("must be numeric, not boolean")
        return value


@app.get("/")
def root():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/predict-page", include_in_schema=False)
def prediction_page():
    return FileResponse(FRONTEND_DIR / "prediction.html")


@app.get("/about", include_in_schema=False)
def about_page():
    return FileResponse(FRONTEND_DIR / "about.html")


@app.get("/health")
def health():
    return {
        "status": "ok" if model is not None and is_configured() else "unavailable",
        "model_loaded": model is not None,
        "supabase_configured": is_configured(),
    }


@app.post("/predict")
def predict(patient: PatientInput):
    if model is None:
        raise HTTPException(status_code=503, detail="The prediction model is unavailable.")
    df = pd.DataFrame([patient.model_dump()])[FEATURES]
    try:
        validate_features(df)
        prediction = int(model.predict(df)[0])
        probability = float(model.predict_proba(df)[0][1])
    except (ValueError, TypeError) as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail="The model could not process this prediction.") from e
    label = "Diabetic" if prediction == 1 else "Non-Diabetic"
    try:
        saved_record = save_prediction(patient.model_dump(), prediction, label, probability)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except Exception as e:
        logger.exception("Could not save prediction to Supabase")
        raise HTTPException(status_code=502, detail="Prediction was made but could not be saved to Supabase.") from e
    return {
        "success": True,
        "record_id": saved_record["id"],
        "prediction": prediction,
        "label": label,
        "probability": round(probability, 4),
        "message": "This is an educational model output, not a medical diagnosis.",
    }
