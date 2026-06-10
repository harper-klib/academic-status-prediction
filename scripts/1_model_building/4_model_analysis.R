# Predicting Student's Academic Completion
# Data Science 3 with R (STAT 301-3)
# Compare models 

# load packages ----
library(tidyverse)
library(tidymodels)

# handle common conflicts
tidymodels_prefer()

# load data ----
load("results/null_fit.rda")
load("results/null_acc_metric.rda")
load("results/null_roc_auc_metric.rda")
load("results/tictoc_null_og.rda")

load("results/tuned_elastic.rda")
load("results/en_acc_metric.rda")
load("results/en_roc_auc_metric.rda")
load("results/tictoc_en_og.rda")

load("results/tuned_bt.rda")
load("results/bt_acc_metric.rda")
load("results/bt_roc_auc_metric.rda")
load("results/tictoc_bt_og.rda")

load("results/ensemble_stack_fit.rda")
load("results/ensemble_accuracy.rda")
load("results/ensemble_roc_auc.rda")
load("results/tictoc_ensemble_og.rda")

load("results/tuned_knn.rda")
load("results/knn_acc_metric.rda")
load("results/knn_roc_auc_metric.rda")
load("results/tictoc_knn_og.rda")

load("results/tuned_mars.rda")
load("results/mars_accuracy.rda")
load("results/mars_roc_auc.rda")
load("results/tictoc_mars_og.rda")

load("results/tuned_nn.rda")
load("results/nn_accuracy.rda")
load("results/nn_roc_auc.rda")
load("results/tictoc_nn_og.rda")

load("results/tuned_rf.rda")
load("results/rf_acc_metric.rda")
load("results/rf_roc_auc_metric.rda")
load("results/tictoc_rf_og.rda")

load("results/tuned_svm.rda")
load("results/svm_acc_metric.rda")
load("results/svm_roc_auc_metric.rda")
load("results/tictoc_svm_og.rda")


baseline_results <- collect_metrics(null_fit) %>% 
  filter(.metric %in% c("roc_auc")) %>% 
  select(.metric, mean, std_err) %>% 
  mutate(model = "Baseline Logistic Regression")

best_elastic <- select_best(tuned_elastic, metric = "roc_auc")

elastic_results <- collect_metrics(tuned_elastic) %>% 
  semi_join(best_elastic, by = c("penalty", "mixture")) %>% 
  filter(.metric %in% c("roc_auc")) %>% 
  select(.metric, mean, std_err, penalty, mixture) %>% 
  mutate(model = "Elastic Net Logistic Regression")

baseline_results # 0.858
elastic_results # 0.953
bt_roc_auc_metric # 0.953
ensemble_roc_auc # 0.956
knn_roc_auc_metric # 0.784 
mars_roc_auc # 0.953
nn_roc_auc # 0.941
rf_roc_auc_metric # 0.946
svm_roc_auc_metric # 0.949

# top 4 models are: ensemble, elastic, boosted trees, and mars 


# Comparison Table --------------------------------------------------------

# collect results per model 
best_null <- select_best(null_fit, metric = "roc_auc")
null_results <- collect_metrics(null_fit) %>%
  filter(.metric %in% c("roc_auc", "accuracy")) %>%
  select(.metric, mean) %>%
  pivot_wider(names_from = .metric, values_from = mean) %>%
  mutate(model = "Baseline (Null)",
         comp_time = tictoc_null_og$runtime)

best_elastic <- select_best(tuned_elastic, metric = "roc_auc")
elastic_results <- collect_metrics(tuned_elastic) %>%
  semi_join(best_elastic, by = c("penalty", "mixture")) %>%
  filter(.metric %in% c("roc_auc", "accuracy")) %>%
  select(.metric, mean) %>%
  pivot_wider(names_from = .metric, values_from = mean) %>%
  mutate(model = "Elastic Net",
         comp_time = tictoc_en_og$runtime)

best_knn <- select_best(tuned_knn, metric = "roc_auc")
knn_results <- collect_metrics(tuned_knn) %>%
  semi_join(best_knn, by = c("neighbors")) %>%
  filter(.metric %in% c("roc_auc", "accuracy")) %>%
  select(.metric, mean) %>%
  pivot_wider(names_from = .metric, values_from = mean) %>%
  mutate(model = "K-Nearest Neighbors",
         comp_time = tictoc_knn_og$runtime)

best_mars <- select_best(tuned_mars, metric = "roc_auc")
mars_results <- collect_metrics(tuned_mars) %>%
  semi_join(best_mars, by = c("num_terms", "prod_degree")) %>%
  filter(.metric %in% c("roc_auc", "accuracy")) %>%
  select(.metric, mean) %>%
  pivot_wider(names_from = .metric, values_from = mean) %>%
  mutate(model = "MARS",
         comp_time = tictoc_mars_og$runtime)

best_nn <- select_best(tuned_nn, metric = "roc_auc")
nn_results <- collect_metrics(tuned_nn) %>%
  semi_join(best_nn, by = c("hidden_units", "penalty")) %>%
  filter(.metric %in% c("roc_auc", "accuracy")) %>%
  select(.metric, mean) %>%
  pivot_wider(names_from = .metric, values_from = mean) %>%
  mutate(model = "Neural Network",
         comp_time = tictoc_nn_og$runtime)

best_rf <- select_best(tuned_rf, metric = "roc_auc")
rf_results <- collect_metrics(tuned_rf) %>%
  semi_join(best_rf, by = c("trees", "mtry", "min_n")) %>%
  filter(.metric %in% c("roc_auc", "accuracy")) %>%
  select(.metric, mean) %>%
  group_by(.metric) %>%
  slice_max(order_by = .data$mean, n = 1, with_ties = FALSE) %>%
  ungroup() %>%
  pivot_wider(names_from = .metric, values_from = mean) %>%
  mutate(model = "Random Forest",
         comp_time = tictoc_rf_og$runtime)

best_bt <- select_best(tuned_bt, metric = "roc_auc")
bt_results <- collect_metrics(tuned_bt) %>%
  semi_join(best_bt, by = c("trees", "mtry", "min_n", "learn_rate")) %>%
  filter(.metric %in% c("roc_auc", "accuracy")) %>%
  select(.metric, mean) %>%
  group_by(.metric) %>%
  slice_max(order_by = .data$mean, n = 1, with_ties = FALSE) %>%
  ungroup() %>%
  pivot_wider(names_from = .metric, values_from = mean) %>%
  mutate(model = "Boosted Trees",
         comp_time = tictoc_bt_og$runtime)

best_svm <- select_best(tuned_svm, metric = "roc_auc")
svm_results <- collect_metrics(tuned_svm) %>%
  semi_join(best_svm, by = c("cost", "rbf_sigma")) %>%
  filter(.metric %in% c("roc_auc", "accuracy")) %>%
  select(.metric, mean) %>%
  pivot_wider(names_from = .metric, values_from = mean) %>%
  mutate(model = "SVM",
         comp_time = tictoc_svm_og$runtime)

ensemble_results <- tibble(
  roc_auc  = ensemble_roc_auc$.estimate,
  accuracy = ensemble_accuracy %>%
    filter(Model_Member != "academic_status") %>%
    pull(Accuracy) %>%
    max()
) %>%
  mutate(model = "Ensemble (Stacked)",
         comp_time = tictoc_ensemble_og$runtime)

# combine and format 
og_models_comp_table <- bind_rows(
  null_results,
  elastic_results,
  knn_results,
  mars_results,
  nn_results,
  rf_results,
  bt_results,
  svm_results,
  ensemble_results
) %>%
  select(model, roc_auc, accuracy, comp_time) %>%
  mutate(
    roc_auc   = round(roc_auc, 4),
    accuracy  = round(accuracy, 4),
    comp_time = paste0(round(comp_time, 1), " s")
  ) %>%
  arrange(desc(roc_auc))

# Save
save(og_models_comp_table, file = "results/og_models_comp_table.rda")


# Best tuning parameters per model type -----------------------------------

elastic_params <- best_elastic %>%
  select(penalty, mixture) %>%
  mutate(model = "Elastic Net")

knn_params <- best_knn %>%
  select(neighbors) %>%
  mutate(model = "K-Nearest Neighbors")

mars_params <- best_mars %>%
  select(num_terms, prod_degree) %>%
  mutate(model = "MARS")

nn_params <- best_nn %>%
  select(hidden_units, penalty) %>%
  mutate(model = "Neural Network")

rf_params <- best_rf %>%
  select(trees, mtry, min_n) %>%
  mutate(model = "Random Forest")

bt_params <- best_bt %>%
  select(trees, mtry, min_n, learn_rate) %>%
  mutate(model = "Boosted Trees")

svm_params <- best_svm %>%
  select(cost, rbf_sigma) %>%
  mutate(model = "SVM")

best_params_table <- bind_rows(
  elastic_params,
  knn_params,
  mars_params,
  nn_params,
  rf_params,
  bt_params,
  svm_params
) %>%
  select(model, everything()) %>%
  pivot_longer(
    cols = -model,
    names_to = "parameter",
    values_to = "value",
    values_drop_na = TRUE
  ) %>%
  mutate(value = round(value, 3)) %>%
  arrange(model)

save(best_params_table, file = "results/best_params_table.rda")
