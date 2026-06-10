# Predicting Student's Academic Completion
# Data Science 3 with R (STAT 301-3)
# Define and tune KNN model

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
knn_spec <- nearest_neighbor(neighbors = tune()) |>
  set_engine("kknn") |>
  set_mode("classification")

# workflow
knn_wkflow <- workflow() |>
  add_model(knn_spec) |>
  add_recipe(rec_basic)

# params and grid
knn_params <- extract_parameter_set_dials(knn_spec) |>
  update(neighbors = neighbors(range = c(1, 40)))

knn_grid <- grid_regular(knn_params, levels = 10)

# tuning
set.seed(444)
tic.clearlog() # clear log
tic("knn_og") # start clock

metrics <- metric_set(roc_auc, accuracy)

tuned_knn <- tune_grid(knn_wkflow, resamples = academics_fold, metrics = metrics,
                       grid = knn_grid, control = control_grid(save_workflow = TRUE))

toc(log = TRUE)

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_knn_og <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# outcome metric
knn_roc_auc_metric <- show_best(tuned_knn, metric = "roc_auc")

knn_acc_metric <- show_best(tuned_knn, metric = "accuracy")

# Save
save(tuned_knn, file = "results/tuned_knn.rda")
save(knn_roc_auc_metric, file = "results/knn_roc_auc_metric.rda")
save(knn_acc_metric, file = "results/knn_acc_metric.rda")
save(tictoc_knn_og, file = "results/tictoc_knn_og.rda")