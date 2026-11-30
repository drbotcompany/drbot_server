from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


st.set_page_config(
    page_title="DRBOT · Predicción por síntomas",
    page_icon="🩺",
    layout="wide",
)
st.title("🩺 DRBOT · Predicción orientativa por síntomas")
st.warning(
    "Proyecto académico. El resultado es una clasificación experimental, "
    "no un diagnóstico ni una recomendación médica."
)

MODEL_PATH = Path(__file__).with_name("drbot_modelos_enfermedad.joblib")
TARGET_ALIASES = ["diseases", "disease", "enfermedad"]
RANDOM_STATE = 42
EVAL_CASES_PER_DISEASE = 5
DEFAULT_MIN_CLASS_SAMPLES = 30


def find_target(columns):
    lookup = {str(column).strip().casefold(): column for column in columns}
    return next((lookup[name] for name in TARGET_ALIASES if name in lookup), None)


def load_dataset(uploaded, min_class_samples=DEFAULT_MIN_CLASS_SAMPLES):
    uploaded.seek(0)
    header = pd.read_csv(uploaded, nrows=0)
    target_col = find_target(header.columns)

    if target_col is None:
        raise ValueError(
            "No encuentro la columna diseases. Carga el archivo data.csv "
            "del dataset Symptoms to Diseases."
        )

    feature_cols = [column for column in header.columns if column != target_col]
    if not feature_cols:
        raise ValueError("El CSV no contiene columnas de síntomas.")

    uploaded.seek(0)
    data = pd.read_csv(
        uploaded,
        dtype={column: "uint8" for column in feature_cols},
        low_memory=False,
    )
    data[target_col] = data[target_col].astype("string").str.strip()
    data = data.dropna(subset=[target_col])
    data = data[data[target_col] != ""].copy()

    if data.empty:
        raise ValueError("El CSV no contiene filas válidas.")

    invalid_values = {
        column: sorted(set(data[column].dropna().unique()) - {0, 1})
        for column in feature_cols
    }
    invalid_values = {column: values for column, values in invalid_values.items() if values}
    if invalid_values:
        raise ValueError(
            "Las columnas de síntomas deben ser binarias (0/1). "
            f"Valores no válidos en: {', '.join(invalid_values)}"
        )

    data[feature_cols] = data[feature_cols].fillna(0).astype("uint8")

    original_rows = len(data)
    data = data.drop_duplicates().reset_index(drop=True)
    duplicate_rows_removed = original_rows - len(data)

    class_counts = data[target_col].value_counts()
    rare_classes = class_counts[class_counts < min_class_samples]
    rare_rows_removed = int(rare_classes.sum())
    rare_classes_removed = int(len(rare_classes))
    valid_classes = class_counts[class_counts >= min_class_samples].index
    data = data[data[target_col].isin(valid_classes)].reset_index(drop=True)

    if data.empty:
        raise ValueError(
            "El filtro ha eliminado todas las enfermedades. "
            "Reduce el mínimo de casos por enfermedad."
        )

    filter_summary = {
        "duplicate_rows_removed": duplicate_rows_removed,
        "rare_rows_removed": rare_rows_removed,
        "rare_classes_removed": rare_classes_removed,
    }
    return data, feature_cols, target_col, filter_summary


def readable_symptom(name):
    return str(name).replace("_", " ").strip().capitalize()


def make_artifact(models, default_model, feature_cols, labels):
    return {
        "models": models,
        "default_model": default_model,
        "feature_cols": list(feature_cols),
        "labels": list(labels),
        "target": "diseases",
        "dataset": "Symptoms to Diseases",
    }


with st.sidebar:
    page = st.radio("Sección", ["Datos", "Entrenamiento y evaluación"])
    min_class_samples = st.slider(
        "Mínimo de casos por enfermedad",
        min_value=1,
        max_value=100,
        value=DEFAULT_MIN_CLASS_SAMPLES,
        help="Se eliminan duplicados exactos y enfermedades con menos casos que este mínimo.",
    )

uploaded = st.file_uploader(
    "Carga data.csv del dataset Symptoms to Diseases",
    type="csv",
)

if uploaded is None:
    st.info("Carga data.csv para inspeccionar los síntomas y entrenar el modelo.")
    st.stop()

try:
    data, feature_cols, target_col, filter_summary = load_dataset(
        uploaded,
        min_class_samples=min_class_samples,
    )
except Exception as exc:
    st.error(f"No se pudo preparar el CSV: {exc}")
    st.stop()

labels = sorted(data[target_col].astype(str).unique().tolist())
st.caption(
    f"{len(data):,} casos · {len(feature_cols)} síntomas · {len(labels)} enfermedades"
)
st.caption(
    "Filtro aplicado: "
    f"{filter_summary['duplicate_rows_removed']:,} duplicados eliminados · "
    f"{filter_summary['rare_rows_removed']:,} casos de "
    f"{filter_summary['rare_classes_removed']:,} enfermedades por debajo del mínimo eliminados"
)

if page == "Datos":
    st.subheader("Distribución de enfermedades")
    st.write(
        "Entradas: síntomas codificados con 0 (ausente) y 1 (presente)."
    )
    st.write(f"Objetivo que se predice: **{target_col}**")
    st.bar_chart(data[target_col].value_counts().head(30))
    st.dataframe(data.head(20), use_container_width=True)

elif page == "Entrenamiento y evaluación":
    test_pct = st.slider(
        "Porcentaje reservado para test",
        min_value=10,
        max_value=30,
        value=20,
        step=5,
    )
    if st.button("Entrenar y evaluar", type="primary"):
        st.session_state.pop("model_metrics", None)
        progress = st.progress(0, text="Preparando los datos…")
        training_status = st.empty()
        try:
            X = data[feature_cols]
            y = data[target_col].astype(str)

            if y.value_counts().min() < 2:
                raise ValueError(
                    "Cada enfermedad necesita al menos dos ejemplos "
                    "para separar entrenamiento y test."
                )

            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=test_pct / 100,
                random_state=RANDOM_STATE,
                stratify=y,
            )

            # Limita la evaluación a cinco casos por enfermedad para que las
            # métricas sean rápidas. El ajuste final usa todo el CSV.
            evaluation_index = y_test.groupby(y_test, sort=False).head(
                EVAL_CASES_PER_DISEASE
            ).index
            X_eval = X_test.loc[evaluation_index]
            y_eval = y_test.loc[evaluation_index]
            st.caption(
                f"Evaluación rápida: {len(y_eval):,} casos de test "
                f"(hasta {EVAL_CASES_PER_DISEASE} por enfermedad)."
            )

            numeric_features = list(feature_cols)
            preprocessor_raw = ColumnTransformer(
                [("num", "passthrough", numeric_features)],
                remainder="drop",
            )
            preprocessor_scaled = ColumnTransformer(
                [("num", StandardScaler(), numeric_features)],
                remainder="drop",
            )

            models = {
                "Random Forest": Pipeline(
                    steps=[
                        ("preprocessor", preprocessor_raw),
                        (
                            "model",
                            RandomForestClassifier(
                                n_estimators=100,
                                max_depth=25,
                                min_samples_leaf=3,
                                max_features="sqrt",
                                n_jobs=1,
                                class_weight="balanced",
                                random_state=RANDOM_STATE,
                            ),
                        ),
                    ]
                ),
                "Red neuronal MLP": Pipeline(
                    steps=[
                        ("preprocessor", preprocessor_scaled),
                        (
                            "model",
                            MLPClassifier(
                                hidden_layer_sizes=(16,),
                                max_iter=300,
                                early_stopping=True,
                                validation_fraction=0.1,
                                n_iter_no_change=10,
                                batch_size=1024,
                                learning_rate_init=0.003,
                                random_state=RANDOM_STATE,
                            ),
                        ),
                    ]
                ),
            }

            metric_rows = []
            for model_name, model in models.items():
                training_status.info(
                    f"Ajustando {model_name} con los datos de entrenamiento…"
                )
                model.fit(X_train, y_train)
                training_status.info(f"Calculando métricas de {model_name}…")
                predictions = model.predict(X_eval)
                metric_rows.append(
                    {
                        "Modelo": model_name,
                        "Accuracy": accuracy_score(y_eval, predictions),
                        "F1 macro": f1_score(
                            y_eval,
                            predictions,
                            average="macro",
                            zero_division=0,
                        ),
                    }
                )

            metrics = pd.DataFrame(metric_rows).set_index("Modelo")
            progress.progress(55, text="Evaluación de los modelos completada")
            st.subheader("Resultados de evaluación")
            st.dataframe(metrics.style.format("{:.3f}"), use_container_width=True)
            st.session_state["model_metrics"] = metrics

            # Entrena ambos pipelines con todas las filas para servirlos en la API.
            for model_name, model in models.items():
                training_status.info(f"Ajustando {model_name} con todos los datos…")
                model.fit(X, y)

            progress.progress(90, text="Modelos finales listos")
            default_model = "Red neuronal MLP"
            artifact = make_artifact(models, default_model, feature_cols, labels)
            training_status.info("Guardando los modelos para la API…")
            joblib.dump(artifact, MODEL_PATH, compress=3)
            progress.progress(100, text="Entrenamiento y guardado completados")
            st.success(
                f"Random Forest y Red neuronal MLP se guardaron en {MODEL_PATH}. "
                f"Modelo predeterminado: {default_model}."
            )
        except Exception as exc:
            training_status.error(f"No se pudo completar el entrenamiento: {exc}")

    if st.session_state.get("model_metrics") is not None:
        st.subheader("Resultados de evaluación")
        st.dataframe(
            st.session_state.model_metrics.style.format("{:.3f}"),
            use_container_width=True,
        )

