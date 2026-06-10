# Predicting Student's Academic Completion
# Data Science 3 with R (STAT 301-3)
# Define and  better tune ensemble model 

library(tidymodels)
library(tidyverse)
library(here)
library(future)
library(tictoc)
library(stacks)

tidymodels_prefer()

load(here("data/clean/academics_fold.rda"))
load(here("results/tuned_elastic_2.rda"))
load(here("results/tuned_mars_ensemble.rda"))
load(here("results/tuned_bt_2.rda"))

# set seed
set.seed(301)

# parallel processing
num_cores <- 3
plan(multisession, workers = num_cores)

# creating stack 
ensemble_stack <- stacks() %>% 
  add_candidates(tuned_elastic_2) %>% 
  add_candidates(tuned_mars_ensemble) %>% 
  add_candidates(tuned_bt_2)

# penalty values for blending
blend_penalty <- c(10^(-6:-1), 0.5, 1, 1.5, 2)

# blend predictions
ensemble_stack_blend <- 
  ensemble_stack %>% 
  blend_predictions(
    penalty = blend_penalty
  )

# saving blended model stack
save(ensemble_stack_blend, file = here("results/ensemble_stack_blend.rda"))

# exploring blended model stack 
autoplot(ensemble_stack_blend)
autoplot(ensemble_stack_blend, type = "weights")

# tune/fit workflow/model ----
tic.clearlog() # clear log
tic("ensemble_model") # start clock

# fitting to training
ensemble_stack_fit <- 
  ensemble_stack_blend %>% 
  fit_members()

toc(log = TRUE)

# extract runtime info
time_log <- tic.log(format = FALSE)

tictoc_ensemble <- tibble(
  model = time_log[[1]]$msg,
  start_time = time_log[[1]]$tic,
  end_time = time_log[[1]]$toc,
  runtime = end_time - start_time
)

# save tuning and metrics files 
save(ensemble_stack_fit, file = here("results/ensemble_stack_fit.rda"))
save(tictoc_ensemble, file = here("results/tictoc_ensemble.rda"))