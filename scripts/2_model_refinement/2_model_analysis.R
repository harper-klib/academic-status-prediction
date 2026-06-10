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

# save ----
