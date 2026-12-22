from pathlib import Path
import joblib
import pandas as pd
import sklearn.compose._column_transformer as _column_transformer
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel


MODEL_PATH = Path(__file__).with_name("drbot_modelo_SVM.joblib")
MODEL_NAME = "SVM"

# scikit-learn 1.6 pickles may reference this private list subclass, removed
# in 1.7. Reintroducing it lets pickle restore the list stored by the
# ColumnTransformer; the actual fitted transformer and classifier stay intact.
if not hasattr(_column_transformer, "_RemainderColsList"):
    class _RemainderColsList(list):
        pass

    _column_transformer._RemainderColsList = _RemainderColsList

app = FastAPI(title="DRBOT - Predicción por síntomas")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5500",
        "http://127.0.0.1:5500",
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class SymptomRequest(BaseModel):
    symptoms: list[str]


def load_artifact():
    if not MODEL_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="No hay modelo entrenado. Entrena primero desde ModeloPredictivo.ipynb",
        )
    try:
        artifact = joblib.load(MODEL_PATH)
        # The current artifact is the fitted SVM pipeline itself. Older
        # training code may instead save a dictionary containing the pipeline
        # and its feature list.
        if isinstance(artifact, dict):
            feature_cols = artifact.get("feature_cols")
            models = artifact.get("models")
            if isinstance(models, dict):
                svm = next(
                    (value for name, value in models.items() if "svm" in str(name).casefold()),
                    None,
                )
            else:
                svm = artifact.get("model")
        else:
            svm = artifact
            preprocessor = getattr(svm, "named_steps", {}).get("preprocessor")
            feature_cols = getattr(preprocessor, "feature_names_in_", None)

        if feature_cols is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    "El archivo guardado no contiene las columnas de síntomas "
                    "esperadas. Genera de nuevo el artefacto SVM desde el notebook."
                ),
            )
        if svm is None:
            raise HTTPException(
                status_code=503,
                detail="El artefacto no contiene un modelo SVM. Vuelve a entrenar y guardar el SVM desde el notebook.",
            )
        return {
            "svm": svm,
            "feature_cols": list(feature_cols),
            "target": artifact.get("target", "diseases") if isinstance(artifact, dict) else "diseases",
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=(
                "No se pudo cargar el artefacto SVM. Comprueba que el artefacto "
                "corresponda a este modelo y que scikit-learn sea compatible. "
                f"Detalle: {exc}"
            ),
        )


def readable_symptom(name: str) -> str:
    return name.replace("_", " ").strip().capitalize()


@app.get("/health")
def health():
    return {
        "api": "ok",
        "modelo_disponible": MODEL_PATH.exists(),
    }


@app.get("/schema")
def schema():
    artifact = load_artifact()
    return {
        "symptoms": [
            {
                "name": name,
                "label": readable_symptom(name),
            }
            for name in artifact["feature_cols"]
        ],
        "target": artifact.get("target", "diseases"),
        "models": [MODEL_NAME],
        "default_model": MODEL_NAME,
    }


@app.post("/predict")
def predict(request: SymptomRequest):
    artifact = load_artifact()
    feature_cols = artifact["feature_cols"]
    selected = set(request.symptoms)

    unknown = sorted(selected.difference(feature_cols))
    if unknown:
        raise HTTPException(
            status_code=422,
            detail="Síntomas desconocidos: "
            + ", ".join(readable_symptom(name) for name in unknown),
        )

    if not selected:
        raise HTTPException(
            status_code=422,
            detail="Selecciona al menos un síntoma.",
        )

    row = {
        column: int(column in selected)
        for column in feature_cols
    }
    patient = pd.DataFrame([row], columns=feature_cols)
    model = artifact["svm"]

    try:
        disease = str(model.predict(patient)[0])
        probabilities = model.predict_proba(patient)[0]
        # Pipeline expone classes_ en versiones recientes de scikit-learn;
        # el último paso funciona también en versiones que no lo expongan.
        classes = getattr(model, "classes_", None)
        if classes is None and hasattr(model, "steps"):
            classes = model.steps[-1][1].classes_
        if classes is None:
            raise ValueError("El modelo no expone las clases de predicción.")
        confidence = float(probabilities.max())
        top_indexes = probabilities.argsort()[-3:][::-1]
        top_predictions = [
            {
                "disease": str(classes[index]),
                "confidence": float(probabilities[index]),
            }
            for index in top_indexes
        ]
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f"No se pudo calcular la predicción: {exc}",
        )

    return {
        "disease": disease,
        "confidence": confidence,
        "top_predictions": top_predictions,
        "model": MODEL_NAME,
    }

