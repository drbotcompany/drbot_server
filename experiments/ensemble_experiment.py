"""
EXPERIMENTO DESCARTADO (DEPRECATED) - NO FORMA PARTE DE LA API DE PRODUCCIÓN

Este módulo contiene el experimento de combinación (ensemble) de los tres modelos
entrenados con Scikit-Learn:

    - SVM Lineal con calibración sigmoide  (modelo oficial de DRBOT)
    - Random Forest                          (drbot_modelos_enfermedad.joblib)
    - Red neuronal MLP                       (drbot_modelos_enfermedad.joblib)

Se mantiene únicamente como documentación y estudio comparativo. NO se importa
desde `api.py` ni afecta al endpoint `/predict` de producción, que usa solo el SVM.

Motivo del descarte de la media de probabilidades:
    Las probabilidades de los tres modelos no son comparables directamente:
    - SVM ya está calibrado (CalibratedClassifierCV, método sigmoide).
    - MLP no está calibrado.
    - Random Forest produce probabilidades casi uniformes (~0.003 frente a 0.002
      esperado por azar con 484 clases).
    Al promediar `predict_proba` en bruto los modelos discrepan (agreement 0.0)
    y no se obtiene una ventaja clara frente al SVM individual.

Alternativa explorada en este experimento: fusión por ranking (rank fusion).
    En lugar de promediar probabilidades, se combinan las POSICIONES (rankings)
    que cada modelo asigna a cada enfermedad, alineando siempre por nombre de
    enfermedad:
    - RRF (Reciprocal Rank Fusion): suma ponderada de 1 / (k + posicion).
    - Media de rangos (Borda): rango medio ponderado (menor es mejor).
    - Votación top-K: cuántos modelos colocan la enfermedad en su top-K.

    Estas variantes son también EXPERIMENTALES. Para adoptar cualquiera habría
    que validarlas con el dataset etiquetado y comprobar que superan al SVM en
    accuracy, F1-macro y top-K accuracy. Sin esa validación, el modelo oficial
    sigue siendo el SVM y estas fusiones quedan solo como estudio comparativo.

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

# Ponderaciones de ejemplo (heurísticas, NO validadas con el dataset)
EQUAL_WEIGHTS = {"SVM": 1 / 3, "Random Forest": 1 / 3, "Red neuronal MLP": 1 / 3}
SVM_HEAVY_WEIGHTS = {"SVM": 0.5, "Random Forest": 0.2, "Red neuronal MLP": 0.3}
SVM_MLP_WEIGHTS = {"SVM": 0.5, "Random Forest": 0.0, "Red neuronal MLP": 0.5}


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


def _rank_diseases(classes, probs):
    """Devuelve [(enfermedad, probabilidad)] ordenado de mayor a menor.

    El desempate es alfabético para que el resultado sea determinista.
    """
    pairs = [(str(c), float(p)) for c, p in zip(classes, probs)]
    pairs.sort(key=lambda item: (-item[1], item[0]))
    return pairs


def _collect_models(selected_symptoms):
    """Ejecuta los tres modelos y devuelve sus rankings alineados por nombre."""
    svm, feature_cols = load_svm()
    old = load_old_models()
    selected = set(selected_symptoms)

    unknown = selected.difference(feature_cols)
    if unknown:
        raise ValueError(f"Síntomas desconocidos: {sorted(unknown)}")
    if not selected:
        raise ValueError("Selecciona al menos un síntoma.")

    patient = _prepare_row(feature_cols, selected)

    outputs = {}

    def _add(name, pipe):
        classes, probs = _proba(pipe, patient)
        ranked = _rank_diseases(classes, probs)
        rank_map = {disease: pos + 1 for pos, (disease, _) in enumerate(ranked)}
        outputs[name] = {
            "ranked": ranked,
            "rank_map": rank_map,
            "prob_map": {disease: prob for disease, prob in ranked},
        }

    _add("SVM", svm)
    for name, pipe in old["models"].items():
        _add(name, pipe)

    return outputs, feature_cols


def _normalize_weights(model_names, weights):
    if weights is None:
        return {name: 1.0 / len(model_names) for name in model_names}
    missing = [name for name in model_names if name not in weights]
    if missing:
        raise ValueError(f"Faltan pesos para: {missing}")
    total = sum(float(weights[name]) for name in model_names)
    if total <= 0:
        raise ValueError("La suma de pesos debe ser positiva.")
    return {name: float(weights[name]) / total for name in model_names}


def _top3(outputs, name):
    top = []
    for disease, prob in outputs[name]["ranked"][:3]:
        top.append({"disease": disease, "confidence": round(prob, 6)})
    return top


def fuse_rankings(outputs, weights=None, rrf_k=60, vote_k=5, top_n=5):
    """Combina rankings de varios modelos.

    Métodos:
      - RRF: sum(w_i / (rrf_k + rank_i)) -> mayor es mejor.
      - Borda: mean_rank = sum(w_i * rank_i) / sum(w_i) -> menor es mejor.
      - Top-K vote: sum(w_i if rank_i <= vote_k else 0) -> mayor es mejor;
        desempate por rango medio y luego por RRF.

    Todos los cálculos se hacen por nombre de enfermedad, no por índice.
    """
    model_names = list(outputs.keys())
    normalized = _normalize_weights(model_names, weights)

    first_model = model_names[0]
    diseases = list(outputs[first_model]["rank_map"].keys())

    rrf_scores = {}
    mean_ranks = {}
    vote_scores = {}

    for disease in diseases:
        rrf = 0.0
        borda = 0.0
        votes = 0.0
        for name in model_names:
            rank = outputs[name]["rank_map"][disease]
            w = normalized[name]
            rrf += w / (rrf_k + rank)
            borda += w * rank
            if rank <= vote_k:
                votes += w
        rrf_scores[disease] = rrf
        mean_ranks[disease] = borda
        vote_scores[disease] = votes

    rrf_order = sorted(diseases, key=lambda d: (-rrf_scores[d], d))
    borda_order = sorted(diseases, key=lambda d: (mean_ranks[d], d))
    vote_order = sorted(
        diseases,
        key=lambda d: (-vote_scores[d], mean_ranks[d], -rrf_scores[d], d),
    )

    def _format(order, scores, score_key):
        items = []
        for pos, disease in enumerate(order[:top_n], start=1):
            items.append(
                {
                    "rank": pos,
                    "disease": disease,
                    "score": round(float(scores[disease]), 6),
                    "score_key": score_key,
                    "model_ranks": {
                        name: outputs[name]["rank_map"][disease]
                        for name in model_names
                    },
                }
            )
        return items

    return {
        "weights": normalized,
        "rrf": {
            "method": "rrf",
            "description": f"Reciprocal Rank Fusion (k={rrf_k}); mayor score es mejor",
            "top_predictions": _format(rrf_order, rrf_scores, "rrf_score"),
        },
        "borda": {
            "method": "mean_rank",
            "description": "Media ponderada de rangos; menor score es mejor",
            "top_predictions": _format(borda_order, mean_ranks, "mean_rank"),
        },
        "topk_vote": {
            "method": f"top{vote_k}_vote",
            "description": f"Votación ponderada top-{vote_k}; mayor score es mejor",
            "top_predictions": _format(vote_order, vote_scores, f"top{vote_k}_weight"),
        },
    }


def predict_ensemble(
    selected_symptoms,
    weights=None,
    rrf_k=60,
    vote_k=5,
    top_n=5,
):
    """Ejecuta los tres modelos y devuelve la comparativa del experimento.

    Incluye:
      - SVM individual (modelo oficial).
      - Top-3 por modelo.
      - Media simple de probabilidades (DEPRECADA, solo como referencia).
      - Fusión por ranking: RRF, media de rangos y votación top-K (EXPERIMENTAL).
    """
    outputs, _ = _collect_models(selected_symptoms)

    model_names = list(outputs.keys())
    normalized = _normalize_weights(model_names, weights)

    per_model = {
        name: {"top_predictions": _top3(outputs, name)}
        for name in model_names
    }

    # Media simple de probabilidades (referencia descartada), alineada por nombre
    diseases = list(outputs[model_names[0]]["prob_map"].keys())
    avg_probs = {
        disease: sum(
            normalized[name] * outputs[name]["prob_map"][disease]
            for name in model_names
        )
        for disease in diseases
    }
    avg_order = sorted(diseases, key=lambda d: (-avg_probs[d], d))
    proba_average_top = [
        {
            "disease": disease,
            "confidence": round(float(avg_probs[disease]), 6),
        }
        for disease in avg_order[:top_n]
    ]

    # Acuerdo: proporción de pares de modelos que coinciden en el top-1
    top1 = [outputs[name]["ranked"][0][0] for name in model_names]
    n = len(top1)
    matching_pairs = sum(
        1 for i in range(n) for j in range(i + 1, n) if top1[i] == top1[j]
    )
    max_pairs = n * (n - 1) // 2
    agreement_ratio = matching_pairs / max_pairs if max_pairs else 1.0

    return {
        "svm": {"top_predictions": per_model["SVM"]["top_predictions"]},
        "per_model": per_model,
        "agreement": {
            "ratio": round(agreement_ratio, 2),
            "matching_pairs": matching_pairs,
            "total_pairs": max_pairs,
            "top1_by_model": dict(zip(model_names, top1)),
        },
        "probability_average": {
            "model": "mean_proba_deprecated",
            "top_predictions": proba_average_top,
        },
        "rank_fusion": fuse_rankings(
            outputs, weights=weights, rrf_k=rrf_k, vote_k=vote_k, top_n=top_n
        ),
    }


def _print_fusion(title, block, model_names):
    print(f"\n{title}")
    for item in block["top_predictions"]:
        ranks = ", ".join(
            f"{name} #{item['model_ranks'][name]}" for name in model_names
        )
        print(
            f"  {item['rank']}. {item['disease']} "
            f"[{item['score_key']}={item['score']}] ({ranks})"
        )


def _print_result(result, title):
    model_names = list(result["per_model"].keys())
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")
    print("Top-3 por modelo:")
    for name in model_names:
        preds = result["per_model"][name]["top_predictions"]
        text = " | ".join(
            f"{p['disease']} ({p['confidence']:.4f})" for p in preds
        )
        print(f"  {name}: {text}")

    agr = result["agreement"]
    print(
        f"\nAcuerdo top-1: {agr['ratio']} "
        f"({agr['matching_pairs']}/{agr['total_pairs']} pares coinciden)"
    )

    print("\n[DESCARTADO] Media simple de probabilidades (referencia):")
    for p in result["probability_average"]["top_predictions"]:
        print(f"  - {p['disease']}: {p['confidence']:.4f}")

    fusion = result["rank_fusion"]
    _print_fusion("[EXPERIMENTAL] RRF (Reciprocal Rank Fusion):", fusion["rrf"], model_names)
    _print_fusion("[EXPERIMENTAL] Media de rangos (Borda):", fusion["borda"], model_names)
    _print_fusion("[EXPERIMENTAL] Votación top-5:", fusion["topk_vote"], model_names)


if __name__ == "__main__":
    demo = ["fever", "cough", "shortness_of_breath"]
    print("Síntomas de prueba:", demo)

    equal_result = predict_ensemble(demo, weights=EQUAL_WEIGHTS)
    _print_result(equal_result, "PESOS IGUALES (1/3 cada modelo)")

    heavy_result = predict_ensemble(demo, weights=SVM_HEAVY_WEIGHTS)
    _print_result(heavy_result, "PESOS HEURÍSTICOS SVM 50% / MLP 30% / RF 20%")

    svm_mlp_result = predict_ensemble(demo, weights=SVM_MLP_WEIGHTS)
    _print_result(svm_mlp_result, "SOLO SVM + MLP (SVM 50% / MLP 50% / RF 0%)")
