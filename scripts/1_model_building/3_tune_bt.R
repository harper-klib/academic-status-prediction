# Predicting Student's Academic Completion
# Data Science 3 with R (STAT 301-3)
# Define and tune boosted trees model

library(tidymodels)
library(tidyverse)
tidymodels_prefer()
library(here)
library(future)
library(stacks)
library(tictoc)

load("recipes/rec_basic_tree.rda")
load("data/clean/academics_fold.rda")

# parallel processing
set.seed(555)
num_cores <- availableCores(logical = FALSE) /2
plan(multisession, workers = num_cores)

# model spec
bt_spec <- boost_tree(trees = tune(), mtry = tune(), min_n = tune(), learn_rate = tune()) |>
  set_engine("xgboost") |>
  set_mode("classification")

# workflow
bt_wkflow <- workflow() |>
  add_model(bt_spec) |>
  add_recipe(rec_basic_tree)

# params and grid
bt_params <- extract_parameter_set_dials(bt_spec) |>
  update(trees = trees(range = c(500, 1200)), mtry = mtry(range = c(3, 19)),
         min_n = min_n(range = c(2, 40)), learn_rate = learn_rate(range = c(-4, -1)))

bt_grid <- grid_regular(bt_params, levels = 5)

# tuning
set.seed(444)
tic.clearlog() # clear log
tic("bt_og") # start clock

metrics <- metric_set(roc_auc, accuracy)

tuned_bt <- tune_grid(bt_wkflow, resamples = academics_fold, metrics = metrics,
                      grid = bt_grid, control = control_stack_grid())

toc(log = TRUE)

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_bt_og <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# outcome metric
bt_roc_auc_metric <- show_best(tuned_bt, metric = "roc_auc")

bt_acc_metric <- show_best(tuned_bt, metric = "accuracy")

# Save
save(tuned_bt, file = "results/tuned_bt.rda")
save(bt_roc_auc_metric, file = "results/bt_roc_auc_metric.rda")
save(bt_acc_metric, file = "results/bt_acc_metric.rda")
save(tictoc_bt_og, file = "results/tictoc_bt_og.rda")