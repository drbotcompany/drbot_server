# Experimentos descartados

## `ensemble_experiment.py` (DEPRECATED)

Experimento de combinación (ensemble) de los tres modelos entrenados:

- **SVM Lineal con calibración sigmoide** (modelo oficial de DRBOT)
- **Random Forest** (`drbot_modelos_enfermedad.joblib`)
- **Red neuronal MLP** (`drbot_modelos_enfermedad.joblib`)

**No forma parte de la API de producción.** `api.py` solo usa el SVM.
Este código se conserva como documentación y estudio comparativo.

### Por qué se descartó

Las probabilidades de los tres modelos no son comparables directamente:

- El SVM ya está calibrado (`CalibratedClassifierCV`, método sigmoide).
- El MLP no está calibrado.
- Random Forest produce probabilidades casi uniformes (~0.003 frente a
  0.002 esperado por azar con 484 clases).

Al promediar `predict_proba` en bruto los modelos discrepan (`agreement: 0.0`)
y no se obtiene una ventaja clara frente al SVM individual.

### Líneas futuras

- Calibrar Random Forest y MLP antes de promediar (`CalibratedClassifierCV`,
  regresión isotónica, etc.).
- Usar fusión por rango (Reciprocal Rank Fusion) en lugar de media de probabilidades.

### Ejecución de la demostración

```bash
python experiments/ensemble_experiment.py
```
