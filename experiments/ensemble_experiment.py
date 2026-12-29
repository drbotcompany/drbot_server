"""
EXPERIMENTO DESCARTADO (DEPRECATED) - NO FORMA PARTE DE LA API DE PRODUCCIÓN

Este módulo contiene el experimento de combinación (ensemble) de los tres modelos
entrenados con Scikit-Learn:

    - SVM Lineal con calibración sigmoide  (modelo oficial de DRBOT)
    - Random Forest                          (drbot_modelos_enfermedad.joblib)
    - Red neuronal MLP                       (drbot_modelos_enfermedad.joblib)

Se mantiene únicamente como documentación y estudio comparativo. NO se importa
desde `api.py` ni afecta al endpoint `/predict` de producción, que usa solo el SVM.

Motivo del descarte:
    Las probabilidades de los tres modelos no son comparables directamente:
    - SVM ya está calibrado (CalibratedClassifierCV, método sigmoide).
    - MLP no está calibrado.
    - Random Forest produce probabilidades casi uniformes (~0.003 frente a 0.002
      esperado por azar con 484 clases).
    Al promediar `predict_proba` en bruto los modelos discrepan (agreement 0.0)
    y no se obtiene una ventaja clara frente al SVM individual.

Posibles líneas futuras:
    - Calibrar Random Forest y MLP antes de promediar (CalibratedClassifierCV,
      regresión isotónica, etc.).
    - Usar fusión por rango (Reciprocal Rank Fusion) en lugar de media de probabilidades.

Uso (demostración):
    python experiments/ensemble_experiment.py
"""

from pathlib import Path

import joblib
import pandas as pd
import sklearn.compose._column_transformer as _column_transformer

# Parche de compatibilidad con artefactos pickleados en scikit-learn 1.6
if not hasattr(_column_transformer, "_RemainderColsList"):
    class _RemainderColsList(list):
        pass
    _column_transformer._RemainderColsList = _RemainderColsList

EXPERIMENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXPERIMENT_DIR.parent
SVM_PATH = REPO_ROOT / "drbot_modelo_SVM.joblib"
OLD_MODELS_PATH = EXPERIMENT_DIR / "drbot_modelos_enfermedad.joblib"


def _to_list(value):
    if value is None:
        return None
    try:
        return list(value)
    except TypeError:
        return value


def load_svm():
    """Carga el pipeline SVM (modelo oficial) y sus columnas de síntomas."""
    if not SVM_PATH.exists():
        raise FileNotFoundError(f"No se encuentra el modelo SVM: {SVM_PATH}")
    svm = joblib.load(SVM_PATH)
    preprocessor = getattr(svm, "named_steps", {}).get("preprocessor")
    feature_cols = _to_list(getattr(preprocessor, "feature_names_in_", None))
    return svm, feature_cols


def load_old_models():
    """Carga el artefacto antiguo con Random Forest y MLP."""
    if not OLD_MODELS_PATH.exists():
        raise FileNotFoundError(
            f"No se encuentra el artefacto de modelos antiguos: {OLD_MODELS_PATH}"
        )
    artifact = joblib.load(OLD_MODELS_PATH)
    return {
        "models": artifact.get("models", {}),
        "feature_cols": _to_list(artifact.get("feature_cols")),
        "labels": _to_list(artifact.get("labels")),
        "default_model": artifact.get("default_model"),
        "target": artifact.get("target", "diseases"),
    }


def _prepare_row(feature_cols, selected):
    row = {column: int(column in selected) for column in feature_cols}
    return pd.DataFrame([row], columns=feature_cols)


def _proba(pipe, patient):
    """Devuelve (clases, probabilidades) de un pipeline."""
    try:
        probs = pipe.predict_proba(patient)[0]
    except Exception:
        # Fallback: usar el clasificador final si el pipeline falla
        probs = pipe.named_steps["model"].predict_proba(patient)[0]
    classes = getattr(pipe, "classes_", None)
    if classes is None and hasattr(pipe, "steps"):
        classes = pipe.steps[-1][1].classes_
    return classes, probs


def predict_ensemble(selected_symptoms):
    """Ejecuta los tres modelos y devuelve el resultado del ensemble (media simple).

    Devuelve un dict con:
        - 'svm': predicción individual del SVM
        - 'ensemble': top-3 de la media de probabilidades + agreement
        - 'per_model': top-1 de cada modelo
    """
    svm, feature_cols = load_svm()
    old = load_old_models()
    selected = set(selected_symptoms)

    unknown = selected.difference(feature_cols)
    if unknown:
        raise ValueError(f"Síntomas desconocidos: {sorted(unknown)}")
    if not selected:
        raise ValueError("Selecciona al menos un síntoma.")

    patient = _prepare_row(feature_cols, selected)

    svm_classes, svm_probs = _proba(svm, patient)

    def _top(classes, probs, k=3):
        idx = probs.argsort()[-k:][::-1]
        return [
            {"disease": str(classes[i]), "confidence": float(probs[i])}
            for i in idx
        ]

    svm_top = _top(svm_classes, svm_probs)

    per_model = {}
    model_probas = []

    # SVM como un modelo más dentro del ensemble
    model_probas.append(svm_probs)
    per_model["SVM"] = svm_top[0]

    for name, pipe in old["models"].items():
        classes, probs = _proba(pipe, patient)
        per_model[name] = _top(classes, probs, k=1)[0]
        model_probas.append(probs)

    avg_proba = sum(model_probas) / len(model_probas)
    labels = old.get("labels") or [str(c) for c in svm_classes]
    ensemble_top = _top(labels, avg_proba)

    # Acuerdo: proporción de modelos que coinciden en el top-1
    top1 = [per_model[name]["disease"] for name in per_model]
    n = len(top1)
    agreement = sum(1 for i in range(n) for j in range(i + 1, n) if top1[i] == top1[j])
    max_pairs = n * (n - 1) / 2
    agreement_ratio = agreement / max_pairs if max_pairs else 1.0

    return {
        "svm": {"top_predictions": svm_top},
        "ensemble": {
            "model": "ensemble_media",
            "top_predictions": ensemble_top,
            "agreement": round(agreement_ratio, 2),
            "models_participated": list(per_model.keys()),
        },
        "per_model": per_model,
    }


if __name__ == "__main__":
    demo = ["fever", "cough", "shortness_of_breath"]
    print("Síntomas de prueba:", demo)
    result = predict_ensemble(demo)
    print("\nSVM (modelo oficial):")
    for p in result["svm"]["top_predictions"]:
        print(f"  - {p['disease']}: {p['confidence']:.4f}")
    print("\nEnsemble (media de los 3 modelos):")
    for p in result["ensemble"]["top_predictions"]:
        print(f"  - {p['disease']}: {p['confidence']:.4f}")
    print("Acuerdo:", result["ensemble"]["agreement"])
    print("\nTop-1 por modelo:")
    for name, pred in result["per_model"].items():
        print(f"  - {name}: {pred['disease']} ({pred['confidence']:.4f})")
