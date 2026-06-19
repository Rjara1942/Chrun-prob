# ============================================================
# 04_train_xgb.R
# XGBoost con validacion cruzada para escoger nrounds, y
# probabilidades de clase sobre el set de testeo.
# ============================================================

library(dplyr)
library(xgboost)
library(recipes)

churn_train <- readRDS(here::here("data", "churn_train.rds"))
churn_test  <- readRDS(here::here("data", "churn_test.rds"))

# --- XGBoost requiere matriz numerica: usamos recipes para
#     dummificar variables categoricas de forma consistente
#     entre train y test --------------------------------------

rec <- recipe(churn ~ ., data = churn_train) |>
  step_dummy(all_nominal_predictors()) |>
  prep(training = churn_train)

train_baked <- bake(rec, new_data = churn_train)
test_baked  <- bake(rec, new_data = churn_test)

x_train <- as.matrix(select(train_baked, -churn))
y_train <- as.numeric(train_baked$churn) - 1  # 0/1

x_test <- as.matrix(select(test_baked, -churn))

dtrain <- xgb.DMatrix(data = x_train, label = y_train)

# --- Validacion cruzada para elegir numero de rondas ----------------

set.seed(2026)
cv <- xgb.cv(
  data = dtrain,
  nrounds = 300,
  nfold = 5,
  objective = "binary:logistic",
  eval_metric = "logloss",
  eta = 0.05,
  max_depth = 4,
  early_stopping_rounds = 20,
  verbose = 0
)

best_nrounds <- cv$best_iteration

# --- Modelo final -----------------------------------------------

xgb_fit <- xgb.train(
  data = dtrain,
  nrounds = best_nrounds,
  objective = "binary:logistic",
  eval_metric = "logloss",
  eta = 0.05,
  max_depth = 4
)

# --- Importancia de variables -------------------------------------

importance_xgb <- xgb.importance(model = xgb_fit)

write.csv(
  importance_xgb,
  here::here("outputs", "tables", "xgb_variable_importance.csv"),
  row.names = FALSE
)

# --- Probabilidades predichas sobre test ---------------------------

prob_xgb <- predict(xgb_fit, x_test)

xgb_results <- tibble(
  obs  = churn_test$churn,
  prob = prob_xgb,
  modelo = "XGBoost"
)

saveRDS(xgb_results, here::here("outputs", "pred_xgb.rds"))
saveRDS(xgb_fit, here::here("outputs", "model_xgb.rds"))
saveRDS(rec, here::here("outputs", "recipe_xgb.rds"))

message("XGBoost entrenado con ", best_nrounds, " rondas (elegidas por CV).")
