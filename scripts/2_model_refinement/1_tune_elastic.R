# Predicting Student's Academic Completion
# Data Science 3 with R (STAT 301-3)
# elastic with better recipe 

library(tidymodels)
library(tidyverse)
library(here)
library(future)
library(tictoc)
library(stacks)

tidymodels_prefer()

load(here("recipes/rec_complex.rda"))
load(here("data/clean/academics_fold.rda"))

# parallel processing ----
set.seed(301)
num_cores <- availableCores(logical = FALSE)/2
plan(multisession, workers = num_cores)

# model specifications ----
elastic_mod <- logistic_reg(penalty = tune(), mixture = tune()) %>% 
  set_engine("glmnet") %>% 
  set_mode("classification")

# hyperparameter tuning values ----
extract_parameter_set_dials(elastic_mod)

elastic_params <- extract_parameter_set_dials(elastic_mod) %>% 
  update(
    penalty = penalty(range = c(-5, 0)), # specify search
    mixture = mixture(range = c(0, 1))
  )

# define grid ------
elastic_grid <- grid_regular(elastic_params, levels = 5) # specify

# define workflow ----
elastic_workflow <- workflow() %>% 
  add_model(elastic_mod) %>% 
  add_recipe(rec_complex)

# tune/fit workflow/model ----
tic.clearlog() # clear log
tic("elastic_complex") # start clock

tuned_elastic_2 <- tune_grid(
  elastic_workflow, 
  resamples = academics_fold,
  grid = elastic_grid,
  metrics = metric_set(accuracy, roc_auc),
  control = control_stack_grid()
)

toc(log = TRUE)

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_en_complex <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# save ----
save(tuned_elastic_2,
     file = here("results/tuned_elastic_2.rda"))
save(
  tictoc_en_complex, 
  file = "results/tictoc_en_complex.rda"
)