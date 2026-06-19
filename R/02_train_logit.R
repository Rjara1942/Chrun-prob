# ============================================================
# 02_train_logit.R
# Modelo logistico como baseline interpretable.
# Reporta odds ratios y guarda probabilidades predichas sobre
# el set de testeo para la comparacion posterior.
# ============================================================

library(dplyr)
library(broom)

churn_train <- readRDS(here::here("data", "churn_train.rds"))
churn_test  <- readRDS(here::here("data", "churn_test.rds"))

logit_fit <- glm(
  churn ~ .,
  data = churn_train,
  family = binomial(link = "logit")
)

# --- Odds ratios con intervalos de confianza ---------------------

odds_ratios <- tidy(logit_fit, conf.int = TRUE, exponentiate = TRUE) |>
  filter(term != "(Intercept)") |>
  arrange(desc(estimate))

write.csv(
  odds_ratios,
  here::here("outputs", "tables", "logit_odds_ratios.csv"),
  row.names = FALSE
)

# --- Probabilidades predichas sobre test --------------------------

prob_logit <- predict(logit_fit, newdata = churn_test, type = "response")

logit_results <- tibble(
  obs  = churn_test$churn,
  prob = prob_logit,
  modelo = "Logit"
)

saveRDS(logit_results, here::here("outputs", "pred_logit.rds"))
saveRDS(logit_fit, here::here("outputs", "model_logit.rds"))

message("Modelo logistico entrenado. AIC: ", round(AIC(logit_fit), 1))
