# Librerías
from pathlib import Path
import joblib
import pandas as pd
import sklearn.compose._column_transformer as _column_transformer
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Constantes
MODEL_PATH = Path(__file__).with_name("drbot_modelo_SVM.joblib")    # Archivo con el modelo entrenado
MODEL_NAME = "SVM"                                                  # Modelo entrenado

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

# Clase para definir los síntomas recibidos en la petición.
class SymptomRequest(BaseModel):
    # Lista de síntomas seleccionados en la aplicación web.
    symptoms: list[str]

# Función para cargar el modelo entrenado desde el archivo.
def load_artifact():
    if not MODEL_PATH.exists():
        # Comprobación de error para modelo no entrenado
        raise HTTPException(
            status_code=503,
            detail="No hay modelo entrenado.",
        )
    try:
        # Cargar el artefacto que vamos a emplear desde el archivo .joblib
        artifact = joblib.load(MODEL_PATH)

        if isinstance(artifact, dict):
            # Buscar los datos del modelo entrenado.
            feature_cols = artifact.get("feature_cols")
            models = artifact.get("models")
            if isinstance(models, dict):
                # Busca el nombre del modelo a recuperar (En caso de que haya más de 1).
                svm = next(
                    (value for name, value in models.items() if "svm" in str(name).casefold()),
                    None,
                )
            else:
                # Obtiene el modelo si el artefacto solo contiene uno.
                svm = artifact.get("model")
        else:
            # Recupera las columnas del preprocesador.
            svm = artifact
            preprocessor = getattr(svm, "named_steps", {}).get("preprocessor")
            feature_cols = getattr(preprocessor, "feature_names_in_", None)

        # En caso de que no haya datos con los que ha sido entrenado el modelo, muestra el error
        if feature_cols is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    "El archivo guardado no contiene las columnas de síntomas esperadas"
                ),
            )
        # En caso de que no haya modelo entrenado, muestra error.
        if svm is None:
            raise HTTPException(
                status_code=503,
                detail="El artefacto no contiene un modelo",
            )
        return {
            # Devuelve el modelo, los síntomas y la variable objetivo a predecir.
            "svm": svm,
            "feature_cols": list(feature_cols),
            "target": artifact.get("target", "diseases") if isinstance(artifact, dict) else "diseases",
        }
    # Vuelve a lanzar los errores HTTP para conservar su código y mensaje.
    except HTTPException:
        raise
    # Lanza excepción en caso de cualquier otro error
    except Exception as exc:
        # Devuelve un error HTTP legible si el modelo no puede procesar la entrada.
        raise HTTPException(
            status_code=500,
            detail=(
                "No se pudo cargar el artefacto "
                f"Detalle: {exc}"
            ),
        )

# Convierte el nombre de un síntoma a un formato legible.
def readable_symptom(name: str) -> str:
    return name.replace("_", " ").strip().capitalize()


# Endpoints habilitados

# Comprueba el estado de la API y si existe el archivo del modelo.
@app.get("/health")
def health():
    return {
        "api": "ok",
        "modelo_disponible": MODEL_PATH.exists(),
    }

# Devuelve los síntomas disponibles, la variable objetivo y el modelo configurado.
@app.get("/schema")
def schema():
    artifact = load_artifact()
    return {
        # Incluye el nombre interno y la etiqueta legible de cada síntoma.
        "symptoms": [
            {
                "name": name,
                "label": readable_symptom(name),
            }
            for name in artifact["feature_cols"]
        ],
        # Indica la variable objetivo y el modelo que se usará para predecir.
        "target": artifact.get("target", "diseases"),
        "models": [MODEL_NAME],
        "default_model": MODEL_NAME,
    }

# Realiza una predicción a partir de los síntomas seleccionados por el usuario.
@app.post("/predict")
def predict(request: SymptomRequest):
    artifact = load_artifact()
    feature_cols = artifact["feature_cols"]
    
    # Guarda los síntomas seleccionados para validarlos y construir la entrada del modelo.
    selected = set(request.symptoms)

    # Rechaza la petición si contiene síntomas que el modelo no reconoce.
    unknown = sorted(selected.difference(feature_cols))
    if unknown:
        raise HTTPException(
            status_code=422,
            detail="Síntomas desconocidos: "
            + ", ".join(readable_symptom(name) for name in unknown),
        )

    # Exige al menos un síntoma para calcular la predicción.
    if not selected:
        raise HTTPException(
            status_code=422,
            detail="Selecciona al menos un síntoma.",
        )

    # Construye una fila con 1 para los síntomas seleccionados y 0 para los demás.
    row = {
        column: int(column in selected)
        for column in feature_cols
    }
    # Crea el DataFrame de entrada respetando el orden de columnas del entrenamiento.
    patient = pd.DataFrame([row], columns=feature_cols)
    model = artifact["svm"]

    try:
        # Calcula las probabilidades para el paciente.
        probabilities = model.predict_proba(patient)[0]
        # Obtiene las etiquetas de las clases que corresponden a esas probabilidades.
        classes = getattr(model, "classes_", model.steps[-1][1].classes_)

        # Ordena los índices por probabilidad y conserva los tres primeros.
        top_indexes = probabilities.argsort()[::-1][:3]
        top_predictions = [
            {
                "disease": str(classes[i]),
                "confidence": float(probabilities[i]),
            }
            for i in top_indexes
        ]

        # Toma el resultado más probable como predicción principal.
        disease = top_predictions[0]["disease"]
        confidence = top_predictions[0]["confidence"]

    except Exception as exc:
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

