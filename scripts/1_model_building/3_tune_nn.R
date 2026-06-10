# Predicting Student's Academic Completion
# Data Science 3 with R (STAT 301-3)
# Define and tune single-layer neural network model

library(tidymodels)
library(tidyverse)
tidymodels_prefer()
library(here)
library(future)
library(stacks)
library(tictoc)

load("recipes/rec_basic.rda")
load("data/clean/academics_fold.rda")

# set seed
set.seed(3105)

# parallel processing
num_cores <- availableCores(logical = FALSE)/2
plan(multisession, workers = num_cores)

# model spec 
nn_spec <- mlp(
  mode = "classification",
  hidden_units = tune(),
  penalty = tune()
) %>% 
  set_engine("nnet", MaxNWts = 5500)

# define workflow 
nn_wkflow <- workflow() %>% 
  add_recipe(rec_basic) %>% 
  add_model(nn_spec)

# hyperparameters and grid 
nn_params <- extract_parameter_set_dials(nn_spec) %>% 
  update(
    hidden_units = hidden_units(range = c(19,25)),
    penalty = penalty(range= c(-3, 0))
  )

nn_grid <- grid_space_filling(nn_params, size = 10)

# tuning 
tic.clearlog() # clear log
tic("nn_og") # start clock

tuned_nn <- nn_wkflow %>% 
  tune_grid(
    resamples = academics_fold,
    grid = nn_grid,
    metrics = metric_set(roc_auc, accuracy),
    control = control_stack_grid()
  )

toc(log = TRUE)

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_nn_og <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)


# metrics
nn_roc_auc <- show_best(tuned_nn, metric = "roc_auc")
nn_accuracy <- show_best(tuned_nn, metric = "accuracy")

# save files
save(tuned_nn, file = here("results/tuned_nn.rda"))
save(nn_roc_auc, file = here("results/nn_roc_auc.rda"))
save(nn_accuracy, file = here("results/nn_accuracy.rda"))
save(tictoc_nn_og, file = "results/tictoc_nn_og.rda")