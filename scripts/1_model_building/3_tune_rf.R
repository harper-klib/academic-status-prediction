# Predicting Student's Academic Completion
# Data Science 3 with R (STAT 301-3)
# Define and tune random forest model

library(tidymodels)
library(tidyverse)
tidymodels_prefer()
library(here)
library(future)
library(tictoc)

load("recipes/rec_basic_tree.rda")
load("data/clean/academics_fold.rda")

# parallel processing
set.seed(555)
num_cores <- availableCores(logical = FALSE) /2
plan(multisession, workers = num_cores)

# model spec
rf_spec <- rand_forest(trees = tune(), mtry = tune(), min_n = tune()) |>
  set_engine("ranger") |>
  set_mode("classification")

# workflow
rf_wkflow <- workflow() |>
  add_model(rf_spec) |>
  add_recipe(rec_basic_tree)

# params and grid
rf_params <- extract_parameter_set_dials(rf_spec) |>
  update(trees = trees(range = c(400, 1000)), mtry = mtry(range = c(3, 19)),
         min_n = min_n(range = c(2, 40)))

rf_grid <- grid_regular(rf_params, levels = 5)

# tuning
set.seed(444)
tic.clearlog() # clear log
tic("rf_og") # start clock

metrics <- metric_set(roc_auc, accuracy)

tuned_rf <- tune_grid(rf_wkflow, resamples = academics_fold, metrics = metrics,
                      grid = rf_grid, control = control_grid(save_workflow = TRUE))

toc(log = TRUE)

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_rf_og <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# outcome metric
rf_roc_auc_metric <- show_best(tuned_rf, metric = "roc_auc")

rf_acc_metric <- show_best(tuned_rf, metric = "accuracy")

# Save
save(tuned_rf, file = "results/tuned_rf.rda")
save(rf_roc_auc_metric, file = "results/rf_roc_auc_metric.rda")
save(rf_acc_metric, file = "results/rf_acc_metric.rda")
save(tictoc_rf_og, file = "results/tictoc_rf_og.rda")