# Predicting Student's Academic Completion
# Data Science 3 with R (STAT 301-3)
# Define and tune SVM model

library(tidymodels)
library(tidyverse)
tidymodels_prefer()
library(here)
library(future)
library(tictoc)

load("recipes/rec_basic.rda")
load("data/clean/academics_fold.rda")

# parallel processing
set.seed(555)
num_cores <- availableCores(logical = FALSE) /2
plan(multisession, workers = num_cores)

# model spec
svm_rad_spec <- svm_rbf(
  mode = "classification", 
  cost = tune(),
  rbf_sigma = tune()
) |>
  set_engine("kernlab")

# workflow
svm_wkflow <- workflow() |>
  add_recipe(rec_basic) |>
  add_model(svm_rad_spec)

# params and grid
svm_params <- extract_parameter_set_dials(svm_rad_spec) |>
  update(cost = cost(range = c(-3, 3)), rbf_sigma = rbf_sigma(range = c(-4, 0)))

svm_grid <- grid_regular(svm_params, levels = 5)

# tuning
set.seed(444)
tic.clearlog() # clear log
tic("svm_og") # start clock

metrics <- metric_set(roc_auc, accuracy)

tuned_svm <- tune_grid(svm_wkflow, resamples = academics_fold, metrics = metrics,
                       grid = svm_grid, control = control_grid(save_workflow = TRUE))

toc(log = TRUE)

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_svm_og <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# outcome metric
svm_roc_auc_metric <- show_best(tuned_svm, metric = "roc_auc")

svm_acc_metric <- show_best(tuned_svm, metric = "accuracy")

# Save
save(tuned_svm, file = "results/tuned_svm.rda")
save(svm_roc_auc_metric, file = "results/svm_roc_auc_metric.rda")
save(svm_acc_metric, file = "results/svm_acc_metric.rda")
save(tictoc_svm_og, file = "results/tictoc_svm_og.rda")