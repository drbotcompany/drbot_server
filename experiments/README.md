# Experimentos descartados

## `ensemble_experiment.py` (EXPERIMENTAL / DEPRECATED)

Experimento de combinación (ensemble) de los tres modelos entrenados:

- **SVM Lineal con calibración sigmoide** (modelo oficial de DRBOT)
- **Random Forest** (`drbot_modelos_enfermedad.joblib`)
- **Red neuronal MLP** (`drbot_modelos_enfermedad.joblib`)

**No forma parte de la API de producción.** `api.py` solo usa el SVM y el
endpoint `/predict` no devuelve ningún campo de ensemble. Este código se
conserva como documentación y estudio comparativo.

### Por qué se descartó la media de probabilidades

Las probabilidades de los tres modelos no son comparables directamente:

- El SVM ya está calibrado (`CalibratedClassifierCV`, método sigmoide).
- El MLP no está calibrado.
- Random Forest produce probabilidades casi uniformes (~0.003 frente a
  0.002 esperado por azar con 484 clases).

Al promediar `predict_proba` en bruto los modelos discrepan (`agreement: 0.0`)
y no se obtiene una ventaja clara frente al SVM individual.

### Alternativa explorada: fusión por ranking

Como alternativa se implementaron tres métodos de fusión por posición,
alineando siempre por **nombre de enfermedad** (no por índice):

- **RRF (Reciprocal Rank Fusion)**: `sum(w_i / (k + rank_i))`, con `k=60`.
  Mayor puntuación es mejor.
- **Media de rangos (Borda)**: `sum(w_i * rank_i) / sum(w_i)`.
  Menor puntuación es mejor.
- **Votación top-5**: suma de pesos de los modelos que colocan la enfermedad
  en su top-5; desempate por rango medio y RRF.

La demo compara pesos iguales, pesos heurísticos (SVM 50 % / MLP 30 % / RF 20 %)
y solo SVM + MLP. **Las ponderaciones son heurísticas, no validadas.**

### Resultado de la demo

Síntomas: `fever`, `cough`, `shortness_of_breath`.

| Modelo | Top-1 | Confianza |
|---|---|---|
| SVM | sepsis | 0.2260 |
| MLP | interstitial lung disease | 0.1589 |
| Random Forest | pain after an operation | 0.0026 |

Con pesos iguales, RRF, Borda y votación top-5 colocan en primer lugar
`interstitial lung disease` (SVM #2, MLP #1, RF #20), por delante de `sepsis`
(SVM #1, MLP #8, RF #193). Con SVM + MLP pasa lo mismo.

Observación importante: la fusión por ranking evita comparar probabilidades de
escalas distintas, pero **no corrige que Random Forest tenga un ranking casi
arbitrario** (sus probabilidades son casi planas). Sin el dataset etiquetado no
se puede afirmar que esta fusión mejore al SVM.

### Líneas futuras

- Validar con el dataset etiquetado: comparar SVM solo frente a RRF, Borda,
  votación top-K y media de probabilidades calibradas usando accuracy,
  F1-macro y top-K accuracy.
- Calibrar Random Forest y MLP antes de combinarlos (`CalibratedClassifierCV`,
  regresión isotónica, etc.).
- Probar a limitar la contribución de cada modelo a su top-K para reducir el
  ruido de las posiciones bajas.

### Ejecución de la demostración

```bash
python experiments/ensemble_experiment.py
```
