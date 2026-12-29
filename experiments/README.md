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

Se implementaron tres métodos de fusión por posición, alineando siempre por
**nombre de enfermedad** (no por índice):

- **RRF (Reciprocal Rank Fusion)**: `sum(w_i / (k + rank_i))`, con `k=60`.
  Mayor puntuación es mejor.
- **Media de rangos (Borda)**: `sum(w_i * rank_i) / sum(w_i)`.
  Menor puntuación es mejor.
- **Votación top-5**: suma de pesos de los modelos que colocan la enfermedad
  en su top-5; desempate por rango medio y RRF.

Además se añadió un **corte top-K por modelo** (`rank_cutoff`): cada modelo
solo aporta para las enfermedades dentro de su top-K. En RRF las demás
aportan 0; en Borda las fuera del top-K se tratan como puesto K+1. Así se
evita que las posiciones bajas de RF (ruido) dominen la fusión.

La demo compara pesos iguales, pesos heurísticos (SVM 50 % / MLP 30 % / RF 20 %)
y solo SVM + MLP. **Las ponderaciones son heurísticas, no validadas.**

### Resultados de las pruebas

Se probaron seis conjuntos de síntomas (`--grid`):

| Caso | Síntomas | Top-1 SVM | Top-1 con fusión (sin corte) | Top-1 con corte top-10 |
|---|---|---|---|---|
| Respiratorio | fiebre, tos, disnea | sepsis | interstitial lung disease | interstitial lung disease |
| Urinario | dolor al orinar, polaquiuria, dolor abdominal bajo, fiebre | urinary tract infection | urinary tract infection | urinary tract infection |
| Neuro | cefalea, mareo, náusea, vómito | drug reaction | intracerebral hemorrhage | labyrinthitis |
| Garganta | dolor de garganta, fiebre, tos, estornudos | tracheitis | tracheitis | tracheitis |
| Piel | erupción, picor, fiebre, fatiga | viral exanthem | lyme disease | impetigo |
| Cardiaco | opresión torácica, dolor punzante, disnea, palpitaciones | pericarditis | pericarditis | pericarditis |

- En 3 de 6 casos (urinario, garganta y cardiaco) la fusión coincide con el SVM.
- En los otros 3 cambia el top-1, y sin corte aparecen resultados poco
  plausibles (`intracerebral hemorrhage`, `lyme disease`) que desaparecen al
  limitar RF a su top-10/top-20 o al excluir RF (SVM + MLP).
- Con solo SVM + MLP, la fusión es estable y suele dar el mismo top-1 que el
  corte top-10.

### Diagnóstico: Random Forest como ruido

`--noise-check` mantiene SVM y MLP fijos y sustituye el ranking de RF por
permutaciones aleatorias (100 ensayos por defecto). En el caso respiratorio
con pesos iguales:

- Sin corte, el top-1 real (`interstitial lung disease`) solo aparece en el
  17 % de las permutaciones; el resultado cambia mucho si se altera RF.
- Con corte top-10, el top-1 real se mantiene en el 95 % de las permutaciones.

En el caso neuro pasa algo similar: sin corte el top-1 real es
`intracerebral hemorrhage` (y permutando RF salen `labyrinthitis`, `concussion`,
etc.); con corte top-10 sale `labyrinthitis` en más del 80 % de las permutaciones.
Conclusión: **el ranking completo de RF es casi ruido**; el corte top-K reduce
su influencia, pero no convierte el ensemble en validado.

### Conclusión

La fusión por ranking evita comparar probabilidades de escalas distintas, pero
**no hay datos etiquetados para demostrar que supere al SVM**. Sin esa
validación, el modelo oficial sigue siendo el SVM y estas fusiones quedan como
estudio comparativo en `experiments/`.

### Líneas futuras

- Validar con el dataset etiquetado: comparar SVM solo frente a RRF, Borda,
  votación top-K y media de probabilidades calibradas usando accuracy,
  F1-macro y top-K accuracy.
- Calibrar Random Forest y MLP antes de combinarlos (`CalibratedClassifierCV`,
  regresión isotónica, etc.).
- Explorar fusión solo SVM + MLP con corte top-K, que fue la variante más
  estable en las pruebas.

### Ejecución

```bash
# Demo completa (pesos iguales, sin corte)
python experiments/ensemble_experiment.py

# Un escenario concreto
python experiments/ensemble_experiment.py --weights svm_mlp --cutoff 10

# Rejilla de escenarios y cutoffs
python experiments/ensemble_experiment.py --grid

# Diagnóstico de ruido de RF
python experiments/ensemble_experiment.py --noise-check --cutoff 10

# Otro conjunto de síntomas
python experiments/ensemble_experiment.py --symptoms "headache,dizziness,nausea,vomiting" --grid
```
