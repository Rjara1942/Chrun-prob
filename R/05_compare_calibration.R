# ============================================================
# 05_compare_calibration.R
# Compara los tres modelos no solo por accuracy, sino por la
# calidad de sus probabilidades: calibracion, Brier score,
# curvas ROC y Precision-Recall.
# ============================================================

library(dplyr)
library(ggplot2)
library(yardstick)
library(pROC)

pred_logit <- readRDS(here::here("outputs", "pred_logit.rds"))
pred_rf    <- readRDS(here::here("outputs", "pred_rf.rds"))
pred_xgb   <- readRDS(here::here("outputs", "pred_xgb.rds"))

all_preds <- bind_rows(pred_logit, pred_rf, pred_xgb) |>
  mutate(
    modelo = factor(modelo, levels = c("Logit", "Random Forest", "XGBoost")),
    obs_num = as.numeric(obs == "Yes")
  )

# --- 1. Brier score por modelo --------------------------------------
# Brier score = MSE de las probabilidades predichas vs. el resultado
# observado (0/1). Mas bajo es mejor. A diferencia del accuracy,
# penaliza estar "mal calibrado" aunque la clasificacion final
# sea correcta.

brier_scores <- all_preds |>
  group_by(modelo) |>
  summarise(
    brier_score = mean((prob - obs_num)^2),
    auc = as.numeric(pROC::auc(obs_num, prob, quiet = TRUE)),
    .groups = "drop"
  )

write.csv(
  brier_scores,
  here::here("outputs", "tables", "brier_auc_comparison.csv"),
  row.names = FALSE
)

print(brier_scores)

# --- 2. Curva de calibracion -----------------------------------------
# Para cada modelo: agrupamos las predicciones en deciles de
# probabilidad y comparamos la probabilidad predicha promedio
# contra la tasa de churn observada en ese grupo. Un modelo bien
# calibrado deberia caer cerca de la diagonal y = x.

calibration_data <- all_preds |>
  group_by(modelo) |>
  mutate(bin = ntile(prob, 10)) |>
  group_by(modelo, bin) |>
  summarise(
    prob_media_predicha = mean(prob),
    tasa_observada = mean(obs_num),
    n = n(),
    .groups = "drop"
  )

p_calibracion <- ggplot(calibration_data,
                         aes(x = prob_media_predicha, y = tasa_observada,
                             color = modelo)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed",
              color = "grey50") +
  geom_line() +
  geom_point(size = 2) +
  labs(
    title = "Curvas de calibracion",
    subtitle = "Mientras mas cerca de la diagonal, mejor calibrado el modelo",
    x = "Probabilidad media predicha (por decil)",
    y = "Tasa de churn observada",
    color = "Modelo"
  ) +
  coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
  theme_minimal()

ggsave(
  here::here("outputs", "figures", "calibracion.png"),
  p_calibracion, width = 7, height = 6, dpi = 150
)

# --- 3. Curvas ROC superpuestas --------------------------------------

roc_logit <- roc(pred_logit$obs, pred_logit$prob, levels = c("No", "Yes"),
                  direction = "<", quiet = TRUE)
roc_rf    <- roc(pred_rf$obs, pred_rf$prob, levels = c("No", "Yes"),
                  direction = "<", quiet = TRUE)
roc_xgb   <- roc(pred_xgb$obs, pred_xgb$prob, levels = c("No", "Yes"),
                  direction = "<", quiet = TRUE)

roc_df <- bind_rows(
  tibble(modelo = "Logit", sens = roc_logit$sensitivities,
         spec = roc_logit$specificities),
  tibble(modelo = "Random Forest", sens = roc_rf$sensitivities,
         spec = roc_rf$specificities),
  tibble(modelo = "XGBoost", sens = roc_xgb$sensitivities,
         spec = roc_xgb$specificities)
)

p_roc <- ggplot(roc_df, aes(x = 1 - spec, y = sens, color = modelo)) +
  geom_line(linewidth = 1) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed",
              color = "grey50") +
  labs(
    title = "Curvas ROC comparadas",
    x = "1 - Especificidad (FPR)",
    y = "Sensibilidad (TPR)",
    color = "Modelo"
  ) +
  coord_equal() +
  theme_minimal()

ggsave(
  here::here("outputs", "figures", "roc_comparacion.png"),
  p_roc, width = 7, height = 6, dpi = 150
)

message("Comparacion completa. Revisa outputs/figures y outputs/tables.")
