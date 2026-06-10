# Predicting Student's Academic Completion
# Data Science 3 with R (STAT 301-3)
# Compare refined models 

# load packages ----
library(tidyverse)
library(tidymodels)

# handle common conflicts
tidymodels_prefer()

# load data ----
load("results/tuned_elastic_2.rda")
load("results/tuned_bt_2.rda")
load("results/tuned_mars_2.rda")
load("results/tictoc_en_complex.rda")
load("results/tictoc_bt_complex.rda")
load("results/tictoc_mars_complex.rda")
load("results/tictoc_ensemble.rda")
load("results/ensemble_stack_fit.rda")
load("results/ensemble_stack_blend.rda")

# en 
best_elastic <- select_best(tuned_elastic_2, metric = "roc_auc")

# 0.953
elastic_results <- collect_metrics(tuned_elastic_2) %>% 
  semi_join(best_elastic, by = c("penalty", "mixture")) %>% 
  filter(.metric %in% c("roc_auc")) %>% 
  select(.metric, mean, std_err, penalty, mixture) %>% 
  mutate(model = "Elastic Net Logistic Regression")

tictoc_en_complex

# bt
# 0.953
bt_roc_auc_2 <- show_best(tuned_bt_2, metric = "roc_auc")

bt_acc_2 <- show_best(tuned_bt_2, metric = "accuracy")

tictoc_bt_complex

# mars 
mars_roc_auc_2 <- show_best(tuned_mars_2, metric = "roc_auc") # 0.953

mars_accuracy_2 <- show_best(tuned_mars_2, metric = "accuracy")

tictoc_mars_complex

# ensemble

best_ensemble_metrics <- ensemble_stack_blend$metrics %>% 
  filter(.metric %in% c("accuracy", "roc_auc")) %>% 
  group_by(.metric) %>% 
  slice_max(mean, n = 1) %>% 
  ungroup() %>% 
  select(model = .config, .metric, mean, std_err)

best_ensemble_metrics # accuracy 0.912, roc_auc 0.957

tictoc_ensemble

# building a comparison table 

elastic_row <- collect_metrics(tuned_elastic_2) %>% 
  semi_join(best_elastic, by = c("penalty", "mixture")) %>% 
  filter(.metric %in% c("roc_auc", "accuracy")) %>% 
  select(.metric, mean, std_err) %>% 
  mutate(model = "Elastic Net")

bt_row <- bind_rows(
  show_best(tuned_bt_2, metric = "roc_auc", n = 1), 
  show_best(tuned_bt_2, metric = "accuracy", n = 1)
) %>% 
  select(.metric, mean, std_err) %>% 
  mutate(model = "Boosted Tree")

mars_row <- bind_rows(
  show_best(tuned_mars_2, metric = "roc_auc", n = 1), 
  show_best(tuned_mars_2, metric = "accuracy", n = 1)
) %>% 
  select(.metric, mean, std_err) %>% 
  mutate(model = "MARS")

ensemble_row <- ensemble_stack_blend$metrics %>% 
  filter(.metric %in% c("accuracy", "roc_auc")) %>% 
  group_by(.metric) %>% 
  slice_max(mean, n = 1) %>% 
  ungroup() %>% 
  select(.metric, mean, std_err) %>% 
  mutate(model = "Ensemble")

runtimes <- bind_rows(
  tictoc_en_complex, 
  tictoc_bt_complex, 
  tictoc_mars_complex, 
  tictoc_ensemble
) %>% 
  mutate(model = c("Elastic Net", "Boosted Tree", "MARS", "Ensemble"))
  select(model, runtime)

model_comparison_table <- bind_rows(elastic_row, bt_row, mars_row, ensemble_row) %>% 
  pivot_wider(
    names_from = .metric, 
    values_from = c(mean, std_err), 
    names_glue = "{.metric}_{.value}"
  ) %>% 
  left_join(runtimes, by = "model") %>% 
  select(model, roc_auc_mean, roc_auc_std_err, accuracy_mean, accuracy_std_err, runtime)

# save ----
save(model_comparison_table, file = here("results/model_comparison_table.rda"))



