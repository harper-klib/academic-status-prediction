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

best_elastic <- select_best(tuned_elastic_2, metric = "roc_auc")

elastic_results <- collect_metrics(tuned_elastic_2) %>% 
  semi_join(best_elastic, by = c("penalty", "mixture")) %>% 
  filter(.metric %in% c("roc_auc")) %>% 
  select(.metric, mean, std_err, penalty, mixture) %>% 
  mutate(model = "Elastic Net Logistic Regression")