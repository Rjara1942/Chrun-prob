# ============================================================
# 03_train_rf.R
# Random Forest via {ranger}, con probabilidades de clase.
# ============================================================

library(dplyr)
library(ranger)

churn_train <- readRDS(here::here("data", "churn_train.rds"))
churn_test  <- readRDS(here::here("data", "churn_test.rds"))

set.seed(2026)

rf_fit <- ranger(
  churn ~ .,
  data = churn_train,
  probability = TRUE,
  num.trees = 500,
  importance = "permutation",
  seed = 2026
)

# --- Importancia de variables -------------------------------------

var_importance <- tibble(
  variable = names(rf_fit$variable.importance),
  importance = rf_fit$variable.importance
) |>
  arrange(desc(importance))

write.csv(
  var_importance,
  here::here("outputs", "tables", "rf_variable_importance.csv"),
  row.names = FALSE
)

# --- Probabilidades predichas sobre test ---------------------------

pred_rf <- predict(rf_fit, data = churn_test)$predictions

rf_results <- tibble(
  obs  = churn_test$churn,
  prob = pred_rf[, "Yes"],
  modelo = "Random Forest"
)

saveRDS(rf_results, here::here("outputs", "pred_rf.rds"))
saveRDS(rf_fit, here::here("outputs", "model_rf.rds"))

message("Random Forest entrenado. OOB prediction error: ",
        round(rf_fit$prediction.error, 4))
