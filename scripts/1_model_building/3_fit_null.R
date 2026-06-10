# Predicting Student's Academic Completion
# Data Science 3 with R (STAT 301-3)
# Define and fit logistic baseline model  

# Load packages ------
library(tidymodels)
library(tidyverse)
library(here)
library(future)
library(tictoc)

tidymodels_prefer()

# Load Recipe and Folds ------
load(here("recipes/rec_basic.rda"))
load(here("data/clean/academics_fold.rda"))

# parallel processing ----
set.seed(301)
num_cores <- availableCores(logical = FALSE) /2
plan(multisession, workers = num_cores)

# model specifications -----
baseline_spec <- logistic_reg() %>% 
  set_mode("classification") %>% 
  set_engine("glm")

# specify workflow ----------
baseline_workflow <- workflow() %>% 
  add_model(baseline_spec) %>% 
  add_recipe(rec_basic)

# fit model -------------------
tic.clearlog() # clear log
tic("null_og") # start clock

null_fit <- baseline_workflow %>% 
  fit_resamples(
    resamples = academics_fold,
    control = control_resamples(save_workflow = TRUE)
  )

toc(log = TRUE)

# Extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_null_og <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# save results ----------
save(null_fit, file = here("results/null_fit.rda"))
save(tictoc_null_og, file = "results/tictoc_null_og.rda")
