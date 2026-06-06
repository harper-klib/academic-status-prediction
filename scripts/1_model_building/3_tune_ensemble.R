# Predicting Student's Academic Completion
# Data Science 3 with R (STAT 301-3)
# Define and tune ensemble model

library(tidymodels)
library(tidyverse)
tidymodels_prefer()
library(here)
library(future)
library(stacks)

load("recipes/rec_basic.rda")
load("data/clean/academics_fold.rda")
load("data/clean/academics_test.rda")

# set seed
set.seed(3105)

# load candidate models 
load("results/tuned_bt.rda")
load("results/tuned_nn.rda")
load("results/tuned_elastic.rda")

# create data stack & fit to training set 
data_stack <- stacks() %>% 
  add_candidates(tuned_nn) %>% 
  add_candidates(tuned_bt) %>% 
  add_candidates(tuned_elastic) %>% 
  blend_predictions() %>% 
  fit_members()

# predict with new data  
ensemble_pred <- 
  bind_cols(
    academics_test, predict(data_stack, academics_test) # predict if graduate or dropout 
  )

ensemble_prob <- 
  bind_cols(
    academics_test, predict(data_stack, academics_test, type= "prob") # compute probabilities of being one case or the other 
  )

# confusion matrix 
ensemble_pred %>% 
  conf_mat(truth = academic_status, estimate = .pred_class) %>% 
  autoplot(type = "heatmap")

# metric for model 
ensemble_roc_auc <- yardstick::roc_auc(
  ensemble_prob,
  truth = academic_status,
  contains(".pred_Dropout")
)

ensemble_accuracy <- pred %>%
  map(~mean(pred$academic_status == .x)) %>%
  as_tibble() %>%
  pivot_longer(everything(), names_to = "Model_Member", values_to = "Accuracy")

save(ensemble_pred, file = here("results/ensemble_pred.rda"))
save(ensemble_prob, file = here("results/ensemble_prob.rda"))
save(ensemble_roc_auc, file = here("results/ensemble_roc_auc.rda"))
save(ensemble_accuracy, file = here("results/ensemble_accuracy.rda"))
