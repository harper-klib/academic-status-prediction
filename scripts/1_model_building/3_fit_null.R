# Predicting Student's Academic Completion
# Data Science 3 with R (STAT 301-3)
# Define and fit logistic baseline model  

# Load packages ------
library(tidymodels)
library(tidyverse)
library(here)
library(future)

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
null_fit <- baseline_workflow %>% 
  fit_resamples(
    resamples = academics_fold,
    control = control_resamples(save_workflow = TRUE)
  )

# save results ----------
save(null_fit, file = here("results/null_fit.rda"))
