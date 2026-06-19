# ============================================================
# run_pipeline.R
# Corre todo el pipeline en orden, de principio a fin.
# Uso: Rscript run_pipeline.R   (desde la raiz del proyecto)
# ============================================================

cat("== 1/5: Cargando y limpiando datos ==\n")
source(here::here("R", "01_load_clean.R"))

cat("\n== 2/5: Entrenando modelo logistico ==\n")
source(here::here("R", "02_train_logit.R"))

cat("\n== 3/5: Entrenando Random Forest ==\n")
source(here::here("R", "03_train_rf.R"))

cat("\n== 4/5: Entrenando XGBoost ==\n")
source(here::here("R", "04_train_xgb.R"))

cat("\n== 5/5: Comparando calibracion y metricas ==\n")
source(here::here("R", "05_compare_calibration.R"))

cat("\nPipeline completo. Revisa la carpeta outputs/.\n")
