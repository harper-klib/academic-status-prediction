# Predicting Student's Academic Completion
# Data Science 3 with R (STAT 301-3)
# Define and better tune mars 

library(tidymodels)
library(tidyverse)
library(here)
library(future)
library(tictoc)
library(stacks)

tidymodels_prefer()

load("recipes/rec_basic.rda") # also does not need interactions 
load("data/clean/academics_fold.rda")

# set seed
set.seed(301)

# parallel processing
num_cores <- 3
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
    num_terms = num_terms(range = c(14,24)), # 14 was best
    prod_degree = prod_degree(range = c(1,2))
  )

mars_grid <- grid_regular(
  x = mars_params, 
  levels = c(num_terms = 5, prod_degree = 2) 
)

# tune/fit workflow/model ----
tic.clearlog() # clear log
tic("mars_complex") # start clock

# tuning 
tuned_mars_2 <- tune_grid(
  mars_wkflow, 
  resamples = academics_fold,
  grid = mars_grid,
  metrics = metric_set(roc_auc, accuracy),
  control = control_grid(save_workflow = TRUE)
)

toc(log = TRUE)

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_mars_complex <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# tuning for ensemble stack 
tuned_mars_ensemble <- tune_grid(
  mars_wkflow, 
  resamples = academics_fold,
  grid = mars_grid,
  metrics = metric_set(roc_auc, accuracy),
  control = control_stack_grid()
)

# save tuning and metrics files 
save(tuned_mars_2, file = here("results/tuned_mars_2.rda"))
save(tuned_mars_ensemble, file = here("results/tuned_mars_ensemble.rda"))
save(
  tictoc_mars_complex, 
  file = "results/tictoc_mars_complex.rda"
)