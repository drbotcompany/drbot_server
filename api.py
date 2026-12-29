# Librerías
from pathlib import Path
import joblib
import pandas as pd
import sklearn.compose._column_transformer as _column_transformer
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Constantes
MODEL_PATH = Path(__file__).with_name("drbot_modelo_SVM.joblib")    # Archivo con el modelo entrenado (SVM actual)
MODEL_NAME = "SVM"                                                  # Nombre del modelo por defecto

# Parche para compatibilidad scikit-learn 1.7+ con ColumnTransformer pickleado en 1.6
if not hasattr(_column_transformer, "_RemainderColsList"):
    class _RemainderColsList(list):
        pass
    _column_transformer._RemainderColsList = _RemainderColsList

# Nombre de la API
app = FastAPI(title="DRBOT - Predicción por síntomas")

# Autoriza las páginas locales del portal a llamar a la API desde el navegador (CORS).
# En el despliegue habrá que añadir aquí el dominio HTTPS del portal.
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
    # Lista de síntomas seleccionados en la aplicación web.
    symptoms: list[str]


# ---------------------------------------------------------------------------
# Utilidades de modelo
# ---------------------------------------------------------------------------

def readable_symptom(name: str) -> str:
    return name.replace("_", " ").strip().capitalize()


def _to_list(val):
    """Convierte a lista si es array/ndarray, otherwise devuelve como está."""
    if val is None:
        return None
    if isinstance(val, (list, tuple)):
        return list(val)
    # Probablemente sea numpy array
    try:
        return list(val)
    except Exception:
        return val


def load_artifact_svm():
    """Carga el artefacto SVM actual (pipeline con CalibratedClassifierCV)."""
    if not MODEL_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="No hay modelo entrenado.",
        )
    try:
        artifact = joblib.load(MODEL_PATH)
        # El artifact puede ser un dict antiguo o un Pipeline actual
        if isinstance(artifact, dict):
            # Artefacto viejo: {"models": {...}, "feature_cols": [...], ...}
            models = artifact.get("models")
            if isinstance(models, dict):
                # Busca cualquier entrada que contenga "svm"
                svm = next(
                    (value for name, value in models.items() if "svm" in str(name).casefold()),
                    None,
                )
            else:
                svm = artifact.get("model")
            if svm is None:
                raise HTTPException(
                    status_code=503,
                    detail="El artefacto no contiene un modelo SVM.",
                )
            feature_cols = _to_list(artifact.get("feature_cols"))
            target = artifact.get("target", "diseases") if isinstance(artifact, dict) else "diseases"
            return {"svm": svm, "feature_cols": feature_cols, "target": target}
        else:
            # Artifact actual: pipeline directamente (SVM pipeline con CalibratedClassifierCV)
            svm = artifact
            # El pipeline tiene steps: [('preprocessor', ...), ('model', CalibratedClassifierCV(...))]
            preprocessor = getattr(svm, "named_steps", {}).get("preprocessor")
            feature_cols = _to_list(
                getattr(preprocessor, "feature_names_in_", None) if preprocessor else None
            )
            # Extraer target si está disponible
            target = getattr(svm, "target_", "diseases") if hasattr(svm, "target_") else "diseases"
            return {"svm": svm, "feature_cols": feature_cols, "target": target}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"No se pudo cargar el artefacto SVM: {exc}",
        )


def load_artifact_ensemble():
    """Carga el artefacto antiguo que contiene Random Forest + MLP.

    El archivo drbot_modelos_enfermedad.joblib (commit df9f4778) guarda un dict:
    {
        "models": {
            "Random Forest": Pipeline(steps=[("preprocessor", ...), ("model", RandomForestClassifier...)]),
            "Red neuronal MLP": Pipeline(steps=[("preprocessor", ...), ("model", MLPClassifier...)]),
        },
        "default_model": "Red neuronal MLP",
        "feature_cols": [...],
        "labels": [...],
        "target": "diseases",
        "dataset": "Symptoms to Diseases",
    }
    """
    old_path = Path(__file__).with_name("drbot_modelos_enfermedad.joblib")
    if not old_path.exists():
        return None
    try:
        artifact = joblib.load(old_path)
        if isinstance(artifact, dict):
            models = artifact.get("models", {})
            feature_cols = _to_list(artifact.get("feature_cols"))
            labels = artifact.get("labels", [])
            target = artifact.get("target", "diseases")
            return {
                "models": models,               # dict name -> Pipeline
                "feature_cols": feature_cols,
                "labels": _to_list(labels) if labels is not None else None,
                "target": target,
            }
        else:
            return None
    except Exception as exc:
        print(f"Warning: no se pudo cargar artefacto ensemble antiguo: {exc}")
        return None


def _prepare_row(feature_cols: list, selected: set) -> pd.DataFrame:
    """Construye el DataFrame de entrada 1×N con 1/0 por síntoma."""
    if not feature_cols:
        return pd.DataFrame()
    row = {column: int(column in selected) for column in feature_cols}
    return pd.DataFrame([row], columns=feature_cols)


def _predict_model(model, patient: pd.DataFrame):
    """Ejecuta predict_proba y devuelve (classes, probabilities)."""
    if patient.empty:
        raise HTTPException(status_code=422, detail="DataFrame de paciente vacío")
    try:
        proba = model.predict_proba(patient)[0]
        classes = model.classes_ if hasattr(model, "classes_") else getattr(model.steps[-1][1], "classes_", None)
        return classes, proba
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Error prediciendo con modelo: {exc}")


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    artifact_svm = load_artifact_svm()
    artifact_ensemble = load_artifact_ensemble()
    has_ensemble = artifact_ensemble is not None
    return {
        "api": "ok",
        "modelo_disponible": True,
        "modelo": MODEL_NAME,
        "modelos_disponibles": {"SVM": True, "ensemble": has_ensemble},
    }


@app.get("/schema")
def schema():
    artifact_svm = load_artifact_svm()
    artifact_ensemble = load_artifact_ensemble()

    # Usar _to_list para asegurar que sea lista Python, no array numpy
    fc_svm = _to_list(artifact_svm.get("feature_cols"))
    fc_ens = _to_list(artifact_ensemble.get("feature_cols")) if artifact_ensemble else None
    feature_cols = fc_svm if fc_svm else (fc_ens if fc_ens else [])

    models_info = [MODEL_NAME]
    if artifact_ensemble and isinstance(artifact_ensemble.get("models"), dict):
        models_info.extend(sorted(artifact_ensemble["models"].keys()))

    return {
        "symptoms": [
            {"name": name, "label": readable_symptom(name)}
            for name in feature_cols
        ],
        "target": artifact_svm.get("target") or artifact_ensemble.get("target") or "diseases",
        "models": models_info,
        "default_model": MODEL_NAME,
    }


@app.post("/predict")
def predict(request: SymptomRequest):
    artifact_svm = load_artifact_svm()
    artifact_ensemble = load_artifact_ensemble()

    feature_cols = _to_list(artifact_svm.get("feature_cols")) or []
    selected = set(request.symptoms)

    # Validación contra los feature_cols del SVM (principal)
    unknown = sorted(selected.difference(set(feature_cols)))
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

    # --- Predicción con SVM (principal) ---
    svm_model = artifact_svm["svm"]
    patient = _prepare_row(feature_cols, selected)
    svm_classes, svm_probs = _predict_model(svm_model, patient)

    # Predicción principal SVM
    top_svm_idx = svm_probs.argsort()[-3:][::-1]
    top_svm_predictions = [
        {"disease": str(svm_classes[i]), "confidence": float(svm_probs[i])}
        for i in top_svm_idx
    ]
    disease_svm = str(top_svm_predictions[0]["disease"])
    confidence_svm = float(top_svm_predictions[0]["confidence"])

    # --- Predicción con ensemble (si está disponible) ---
    ensemble_result = None
    if artifact_ensemble and isinstance(artifact_ensemble.get("models"), dict):
        models_dict = artifact_ensemble["models"]
        try:
            # Collect probas from each model
            model_probas = []
            model_names = []
            for name, pipe in models_dict.items():
                try:
                    classes, proba = _predict_model(pipe, patient)
                except Exception:
                    # Intento alternativo: usar solo el classifier del pipeline
                    clf = pipe.named_steps["model"]
                    classes, proba = _predict_model(clf, patient)
                model_probas.append(proba)
                model_names.append(name)

            # Media simple de probabilidades (candidato ensemble)
            avg_proba = sum(model_probas) / len(model_probas)

            # Top-3 del ensemble usando las labels guardadas o las classes del primer modelo
            classes = artifact_ensemble.get("labels")
            if classes is None:
                first_pipe = list(models_dict.values())[0]
                classes = first_pipe.classes_ if hasattr(first_pipe, "classes_") else getattr(first_pipe.steps[-1][1], "classes_", None)

            top_idx = avg_proba.argsort()[-3:][::-1]
            top_ensemble_predictions = [
                {"disease": str(classes[i]), "confidence": float(avg_proba[i])}
                for i in top_idx
            ]

            # Acuerdo: cuántos de los modelos coinciden en el top-1
            top1_per_model = []
            for proba in model_probas:
                mi = proba.argmax()
                top1_per_model.append(str(classes[mi]) if classes is not None else str(proba[mi]))
            agreement = sum(
                1 for i in range(len(model_names) - 1)
                if top1_per_model[i] == top1_per_model[i + 1]
            ) / (len(model_names) - 1) if len(model_names) > 1 else 1.0

            ensemble_result = {
                "model": "ensemble_media",
                "top_predictions": top_ensemble_predictions,
                "agreement": round(float(agreement), 2),
                "models_participated": model_names,
            }
        except Exception as exc:
            print(f"Warning: ensemble calculation failed: {exc}")
            ensemble_result = {
                "model": "ensemble_media",
                "error": str(exc),
                "top_predictions": [],
                "agreement": 0.0,
                "models_participated": [],
            }

    # --- Devolver respuesta unificada ---
    return {
        "disease": disease_svm,
        "confidence": confidence_svm,
        "top_predictions": top_svm_predictions,
        "model": MODEL_NAME,
        # Campos adicionales para el frontend y la memoria del proyecto
        "ensemble": ensemble_result,  # None si no hay artefacto viejo; si hay, dict con top-k y agreement
        "models_available": [
            MODEL_NAME,
        ]
        + (sorted(artifact_ensemble["models"].keys()) if (artifact_ensemble and isinstance(artifact_ensemble.get("models"), dict)) else []),
    }
