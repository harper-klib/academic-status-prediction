# Predicting Student's Academic Completion
# Data Science 3 with R (STAT 301-3)
# Define and tune mars model

library(tidymodels)
library(tidyverse)
tidymodels_prefer()
library(here)
library(future)
library(tictoc)

load("recipes/rec_basic.rda")
load("data/clean/academics_fold.rda")

# set seed
set.seed(3105)

# parallel processing
num_cores <- availableCores(logical = FALSE)/2
plan(multisession, workers = num_cores)

# model spec
mars_spec <- mars(
  num_terms = tune(), 
  prod_degree = tune()
) %>% 
  set_mode("classification") %>% 
  set_engine("earth")

# define workflow 
mars_wkflow <- workflow() %>% 
  add_model(mars_spec) %>% 
  add_recipe(rec_basic)

# params and grid 
mars_params <- extract_parameter_set_dials(mars_spec) %>% 
  update(
    num_terms = num_terms(range = c(11,18)),
    prod_degree = prod_degree(range = c(1,2))
  )

mars_grid <- grid_regular(
  x = mars_params, 
  levels = 10
)

# tuning 
tic.clearlog() # clear log
tic("mars_og") # start clock

tuned_mars <- tune_grid(
  mars_wkflow, 
  resamples = academics_fold,
  grid = mars_grid,
  metrics = metric_set(roc_auc, accuracy),
  control = control_grid(save_workflow = TRUE)
)

toc(log = TRUE)

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_mars_og <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# metrics

mars_roc_auc <- show_best(tuned_mars, metric = "roc_auc")
mars_accuracy <- show_best(tuned_mars, metric = "accuracy")

# save tuning and metrics files 
save(tuned_mars, file = here("results/tuned_mars.rda"))
save(mars_roc_auc, file = here("results/mars_roc_auc.rda"))
save(mars_accuracy, file = here("results/mars_accuracy.rda"))
save(tictoc_mars_og, file = "results/tictoc_mars_og.rda")