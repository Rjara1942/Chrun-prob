# churn-prob-compare

Comparación de tres modelos de clasificación binaria —regresión logística,
Random Forest y XGBoost— para predecir el abandono de clientes (*churn*),
con énfasis en la **calidad de las probabilidades predichas** y no solo en
el accuracy final.

## Motivación

La mayoría de los tutoriales de clasificación se detienen en accuracy o
AUC. Pero en problemas de negocio reales (¿a qué cliente le ofrezco un
descuento de retención?), lo que importa es si la probabilidad predicha
*significa* lo que dice: un cliente con 80% de probabilidad de churn
predicha debería abandonar, en la práctica, cerca del 80% de las veces.
Este proyecto compara los tres modelos usando:

- **Brier score**: error cuadrático medio entre probabilidad predicha y
  resultado observado.
- **Curvas de calibración**: probabilidad predicha vs. tasa observada,
  por decil.
- **Curvas ROC**: poder de discriminación clásico, para contraste.

## Datos

Se usa el dataset público **Telco Customer Churn** (IBM), disponible en
Kaggle:

<https://www.kaggle.com/datasets/blastchar/telco-customer-churn>

Por la licencia de Kaggle, el CSV no se versiona en este repositorio.
Para reproducir el proyecto:

1. Descarga `WA_Fn-UseC_-Telco-Customer-Churn.csv` desde el link de
   arriba (requiere cuenta gratuita de Kaggle).
2. Renómbralo a `telco_churn.csv`.
3. Guárdalo en `data/raw/telco_churn.csv`.

El dataset tiene ~7,000 filas y 21 columnas: variables demográficas
(género, si es adulto mayor, tiene pareja/dependientes), de servicio
(tipo de internet, contrato, método de pago) y de facturación
(cargos mensuales, cargos totales), con la variable objetivo `Churn`
(Yes/No).

## Estructura del proyecto

```
churn-prob-compare/
├── R/
│   ├── 01_load_clean.R          # carga, limpieza, split train/test
│   ├── 02_train_logit.R         # regresion logistica + odds ratios
│   ├── 03_train_rf.R            # random forest (ranger)
│   ├── 04_train_xgb.R           # xgboost con CV para nrounds
│   └── 05_compare_calibration.R # brier score, calibracion, ROC
├── data/
│   └── raw/                     # CSV original (no versionado)
├── outputs/
│   ├── figures/                 # graficos generados (PNG)
│   └── tables/                  # tablas CSV de resultados
├── run_pipeline.R               # corre todo el pipeline de una vez
├── DESCRIPTION                  # metadatos del proyecto
├── renv.lock                    # versiones exactas de paquetes (generar localmente)
└── .gitignore
```

## Cómo correrlo

### 1. Clonar e inicializar el entorno

```bash
git clone https://github.com/<tu-usuario>/churn-prob-compare.git
cd churn-prob-compare
```

Abre `R` o RStudio en esta carpeta y corre:

```r
install.packages("renv")
renv::init()
```

Esto detectará los paquetes usados en el código (`dplyr`, `readr`,
`janitor`, `broom`, `ranger`, `xgboost`, `recipes`, `ggplot2`,
`yardstick`, `pROC`, `here`) y generará/actualizará `renv.lock` con las
versiones exactas. Para restaurar el entorno en otra máquina más
adelante, basta con `renv::restore()`.

### 2. Descargar los datos

Sigue las instrucciones de la sección **Datos** arriba.

### 3. Correr el pipeline completo

```r
source("run_pipeline.R")
```

o desde la terminal:

```bash
Rscript run_pipeline.R
```

Esto deja en `outputs/figures/` las curvas de calibración y ROC, y en
`outputs/tables/` los odds ratios del logit, la importancia de
variables de RF y XGBoost, y la tabla comparativa de Brier score/AUC.

### 4. Correr scripts individuales

Cada script en `R/` puede correrse por separado (en orden, ya que
`02`–`05` dependen de los `.rds` generados por `01`):

```r
source("R/01_load_clean.R")
source("R/02_train_logit.R")
# etc.
```

## Resultados esperados (a completar tras correr el pipeline)

| Modelo         | Brier score | AUC |
|----------------|-------------|-----|
| Logit          | —           | —   |
| Random Forest  | —           | —   |
| XGBoost        | —           | —   |

*(Esta tabla se llena con el contenido de
`outputs/tables/brier_auc_comparison.csv` una vez corrido el pipeline.)*

## Próximos pasos posibles

- Agregar calibración post-hoc (Platt scaling o isotonic regression) si
  algún modelo sale mal calibrado.
- Incluir SHAP values para XGBoost como complemento a la importancia de
  variables por ganancia.
- Validación cruzada anidada en vez de un solo split train/test.

## Licencia

MIT. El dataset Telco Customer Churn está sujeto a su propia licencia en
Kaggle (uso educativo/no comercial).
