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
load("results/tuned_elastic.rda")
load("results/bt_roc_auc_metric.rda")
load("results/ensemble_roc_auc.rda")
load("results/knn_roc_auc_metric.rda")
load("results/mars_roc_auc.rda")
load("results/nn_roc_auc.rda")
load("results/rf_roc_auc_metric.rda")
load("results/svm_roc_auc_metric.rda")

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