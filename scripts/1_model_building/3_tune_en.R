# Predicting Student's Academic Completion
# Data Science 3 with R (STAT 301-3)
# Define and tune elastic net model

library(tidymodels)
library(tidyverse)
tidymodels_prefer()
library(here)
library(future)
library(stacks)
library(tictoc)

load(here("recipes/rec_basic.rda"))
load(here("data/clean/academics_fold.rda"))

# parallel processing ----
set.seed(301)
num_cores <- availableCores(logical = FALSE) /2
plan(multisession, workers = num_cores)

# model specifications ----
elastic_mod <- logistic_reg(penalty = tune(), mixture = tune()) %>% 
  set_engine("glmnet") %>% 
  set_mode("classification")

# hyperparameter tuning values ----
extract_parameter_set_dials(elastic_mod)

elastic_params <- extract_parameter_set_dials(elastic_mod) %>% 
  update(
    penalty = penalty(range = c(-10, 0)),
    mixture = mixture(range = c(0, 1))
  )

# define grid ------
elastic_grid <- grid_regular(elastic_params, levels = 10)

# define workflow ----
elastic_workflow <- workflow() %>% 
  add_model(elastic_mod) %>% 
  add_recipe(rec_basic)

tic.clearlog() # clear log
tic("en_og") # start clock

tuned_elastic <- tune_grid(
  elastic_workflow, 
  resamples = academics_fold,
  grid = elastic_grid,
  metrics = metric_set(accuracy, roc_auc),
  control = control_stack_grid()
)
toc(log = TRUE)

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_en_og <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# outcome metric
en_roc_auc_metric <- show_best(tuned_elastic, metric = "roc_auc")

en_acc_metric <- show_best(tuned_elastic, metric = "accuracy")

save(tuned_elastic,
     file = here("results/tuned_elastic.rda"))
save(en_roc_auc_metric, file = "results/en_roc_auc_metric.rda")
save(en_acc_metric, file = "results/en_acc_metric.rda")
save(tictoc_en_og, file = "results/tictoc_en_og.rda")