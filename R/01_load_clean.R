# ============================================================
# 01_load_clean.R
# Carga y limpieza del dataset "Telco Customer Churn" (IBM).
#
# El dataset original se distribuye en Kaggle:
# https://www.kaggle.com/datasets/blastchar/telco-customer-churn
#
# Como Kaggle requiere autenticación para descargar vía API,
# este script asume que el CSV ya fue descargado manualmente y
# guardado en data/raw/telco_churn.csv. Instrucciones de descarga
# manual están en el README.
# ============================================================

library(dplyr)
library(readr)
library(janitor)

raw_path <- here::here("data", "raw", "telco_churn.csv")

if (!file.exists(raw_path)) {
  stop(
    "No se encontro el archivo en ", raw_path, "\n",
    "Descarga el dataset desde Kaggle y guardalo con ese nombre.\n",
    "Ver instrucciones en README.md, seccion 'Datos'."
  )
}

churn_raw <- read_csv(raw_path, show_col_types = FALSE) |>
  clean_names()

# --- Limpieza --------------------------------------------------

churn_clean <- churn_raw |>
  # TotalCharges viene como texto con algunos espacios en blanco
  # (clientes con tenure = 0, recien llegados, sin cobro aun)
  mutate(
    total_charges = suppressWarnings(as.numeric(total_charges))
  ) |>
  filter(!is.na(total_charges)) |>
  mutate(
    churn = factor(churn, levels = c("No", "Yes")),
    senior_citizen = factor(senior_citizen, levels = c(0, 1),
                             labels = c("No", "Yes")),
    # variables categoricas como factor explicito
    across(
      where(is.character) & !any_of("customer_id"),
      as.factor
    )
  ) |>
  select(-customer_id)

# --- Particion train / test ------------------------------------

set.seed(2026)
n <- nrow(churn_clean)
train_idx <- sample(seq_len(n), size = floor(0.75 * n))

churn_train <- churn_clean[train_idx, ]
churn_test  <- churn_clean[-train_idx, ]

# --- Guardar para los siguientes scripts -------------------------

saveRDS(churn_train, here::here("data", "churn_train.rds"))
saveRDS(churn_test,  here::here("data", "churn_test.rds"))

message(
  "Datos listos: ", nrow(churn_train), " filas de entrenamiento, ",
  nrow(churn_test), " de testeo. Tasa de churn (train): ",
  round(mean(churn_train$churn == "Yes"), 3)
)
