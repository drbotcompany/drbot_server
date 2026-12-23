from pathlib import Path
import joblib
import pandas as pd
import sklearn.compose._column_transformer as _column_transformer
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel


MODEL_PATH = Path(__file__).with_name("drbot_modelo_SVM.joblib")
MODEL_NAME = "SVM"

# Algunos modelos guardados con versiones anteriores de scikit-learn guardan
# una referencia a esta clase interna. Se define el nombre para que joblib
# pueda reconstruir el ColumnTransformer al cargar el artefacto.
if not hasattr(_column_transformer, "_RemainderColsList"):
    class _RemainderColsList(list):
        pass

    _column_transformer._RemainderColsList = _RemainderColsList

app = FastAPI(title="DRBOT - Predicción por síntomas")
# Autoriza las páginas locales del portal a llamar a la API desde el navegador.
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
    # El cliente envía los nombres internos de los síntomas seleccionados.
    symptoms: list[str]


def load_artifact():
    """Carga el modelo y valida que incluya las columnas de síntomas."""
    if not MODEL_PATH.exists():
        # La API no puede predecir si no se ha copiado el modelo junto a api.py.
        raise HTTPException(
            status_code=503,
            detail="No hay modelo entrenado.",
        )
    try:
        # Hay artefactos antiguos guardados como diccionario y artefactos
        # actuales que contienen directamente el pipeline entrenado.
        artifact = joblib.load(MODEL_PATH)

        if isinstance(artifact, dict):
            # Extrae las columnas y busca el clasificador SVM entre los modelos guardados.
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
            # Para un pipeline directo, recupera las columnas del preprocesador.
            svm = artifact
            preprocessor = getattr(svm, "named_steps", {}).get("preprocessor")
            feature_cols = getattr(preprocessor, "feature_names_in_", None)

        if feature_cols is None:
            # Sin esta lista no se pueden ordenar ni validar los síntomas recibidos.
            raise HTTPException(
                status_code=503,
                detail=(
                    "El archivo guardado no contiene las columnas de síntomas esperadas"
                ),
            )
        if svm is None:
            raise HTTPException(
                status_code=503,
                detail="El artefacto no contiene un modelo",
            )
        return {
            # Devuelve un formato uniforme, independientemente de cómo se guardó el artefacto.
            "svm": svm,
            "feature_cols": list(feature_cols),
            "target": artifact.get("target", "diseases") if isinstance(artifact, dict) else "diseases",
        }
    except HTTPException:
        # Vuelve a lanzar los errores intencionados sin convertirlos en error 500.
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=(
                "No se pudo cargar el artefacto "
                f"Detalle: {exc}"
            ),
        )


def readable_symptom(name: str) -> str:
    """Convierte el nombre interno de un síntoma en una etiqueta legible."""
    # Ejemplo: "dolor_de_cabeza" se muestra como "Dolor de cabeza".
    return name.replace("_", " ").strip().capitalize()


@app.get("/health")
def health():
    """Informa si la API responde y si el archivo del modelo está disponible."""
    # Esta comprobación confirma que el servicio está activo y que el archivo existe.
    # No carga el modelo ni verifica que el artefacto sea válido.
    return {
        "api": "ok",
        "modelo_disponible": MODEL_PATH.exists(),
    }


@app.get("/schema")
def schema():
    """Devuelve la lista de síntomas y los modelos disponibles para el portal."""
    artifact = load_artifact()
    return {
        # "name" se envía en la petición; "label" es el texto que ve el usuario.
        "symptoms": [
            {
                "name": name,
                "label": readable_symptom(name),
            }
            for name in artifact["feature_cols"]
        ],
        # Indica la variable que predice el modelo y los nombres del modelo publicado.
        "target": artifact.get("target", "diseases"),
        "models": [MODEL_NAME],
        "default_model": MODEL_NAME,
    }


@app.post("/predict")
def predict(request: SymptomRequest):
    """Predice una enfermedad a partir de los síntomas seleccionados."""
    artifact = load_artifact()
    feature_cols = artifact["feature_cols"]
    # Un conjunto elimina selecciones duplicadas y permite comparar síntomas fácilmente.
    selected = set(request.symptoms)

    # Rechaza valores que el modelo no conoce antes de preparar la entrada.
    unknown = sorted(selected.difference(feature_cols))
    if unknown:
        raise HTTPException(
            status_code=422,
            detail="Síntomas desconocidos: "
            + ", ".join(readable_symptom(name) for name in unknown),
        )

    # No se calcula una predicción si no se ha marcado ningún síntoma.
    if not selected:
        raise HTTPException(
            status_code=422,
            detail="Selecciona al menos un síntoma.",
        )

    # Construye una fila binaria completa: 1 para los síntomas elegidos y 0
    # para los demás, respetando exactamente el orden usado al entrenar.
    row = {
        column: int(column in selected)
        for column in feature_cols
    }
    patient = pd.DataFrame([row], columns=feature_cols)
    model = artifact["svm"]

    try:
        # Obtiene la clase ganadora y las probabilidades para todas las clases.
        disease = str(model.predict(patient)[0])
        probabilities = model.predict_proba(patient)[0]
        
        # Las clases pueden estar expuestas por el pipeline o por su clasificador final.
        classes = getattr(model, "classes_", None)
        if classes is None and hasattr(model, "steps"):
            classes = model.steps[-1][1].classes_
        if classes is None:
            raise ValueError("El modelo no expone las clases de predicción.")
        confidence = float(probabilities.max())
        # Ordena las probabilidades y selecciona hasta tres resultados para mostrar.
        top_indexes = probabilities.argsort()[-3:][::-1]
        top_predictions = [
            {
                "disease": str(classes[index]),
                "confidence": float(probabilities[index]),
            }
            for index in top_indexes
        ]
    except Exception as exc:
        # Devuelve un error HTTP legible si el modelo no puede procesar la entrada.
        raise HTTPException(
            status_code=422,
            detail=f"No se pudo calcular la predicción: {exc}",
        )

    # Estructura de respuesta que consume la interfaz web.
    return {
        "disease": disease,
        "confidence": confidence,
        "top_predictions": top_predictions,
        "model": MODEL_NAME,
    }

