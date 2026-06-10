# Predicting Student's Academic Completion
# Data Science 3 with R (STAT 301-3)
# Define and better tune bt 

library(tidymodels)
library(tidyverse)
library(here)
library(future)
library(tictoc)
library(stacks)

tidymodels_prefer()

load("recipes/rec_basic_tree.rda")
load("data/clean/academics_fold.rda")

# parallel processing
set.seed(301)
num_cores <- availableCores(logical = FALSE) /2
plan(multisession, workers = num_cores)

# model spec
bt_spec <- boost_tree(trees = 500, mtry = tune(), min_n = tune(), learn_rate = tune()) |>
  set_engine("xgboost") |>
  set_mode("classification")

# workflow
bt_wkflow <- workflow() |>
  add_model(bt_spec) |>
  add_recipe(rec_basic_tree)

# params and grid
bt_params <- extract_parameter_set_dials(bt_spec) |>
  update(mtry = mtry(range = c(11, 27)),
         min_n = min_n(range = c(2, 10)), learn_rate = learn_rate(range = c(-4, -1)))

bt_grid <- grid_regular(bt_params, levels = 5)

# tune/fit workflow/model ----
tic.clearlog() # clear log
tic("bt_complex") # start clock

# tuning
metrics <- metric_set(roc_auc, accuracy)

tuned_bt_2 <- tune_grid(bt_wkflow, resamples = academics_fold, metrics = metrics,
                      grid = bt_grid, control = control_stack_grid())

toc(log = TRUE)

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_bt_complex <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# Save
save(tuned_bt_2, file = "results/tuned_bt_2.rda")
save(
  tictoc_bt_complex, 
  file = "results/tictoc_bt_complex.rda"
)