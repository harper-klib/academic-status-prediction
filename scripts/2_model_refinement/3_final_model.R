# Predicting Student's Academic Completion
# Data Science 3 with R (STAT 301-3)
# Train and analyze final model

library(tidymodels)
library(tidyverse)
library(here)
library(future)
library(tictoc)
library(stacks)

tidymodels_prefer()

load("data/clean/academics_test.rda")
load("results/ensemble_stack_fit.rda")
load("results/ensemble_stack_blend.rda")

# predict on test set
ensemble_pred <- ensemble_stack_fit %>% 
  predict(academics_test) %>% 
  bind_cols(
    predict(ensemble_stack_fit, academics_test, type = "prob"), 
    academics_test
  )

# assess trained ensemble model
ensemble_metrics <- ensemble_pred %>% 
  metrics(truth = academic_status, estimate = .pred_class, .pred_Dropout)  

# confusion matrix 

conf_matrix_visual <- conf_mat(ensemble_pred, truth = academic_status, estimate = .pred_class) %>% 
  autoplot(type = "heatmap")

conf_matrix <- conf_mat(ensemble_pred, truth = academic_status, estimate = .pred_class)

# saving 
save(ensemble_pred, file = "results/ensemble_pred.rda")
save(ensemble_metrics, file = "results/ensemble_metrics.rda")
save(conf_matrix, file = "results/conf_matrix.rda")
save(conf_matrix_visual, file = "results/conf_matrix_visual.rda")
