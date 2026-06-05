# Predicting Student's Academic Completion
# Data Science 3 with R (STAT 301-3)
# Simple recipes 

library(tidymodels)
library(tidyverse)
tidymodels_prefer()
library(here)

load(here("data/clean/academics_train.rda"))

# Simple Recipe Basic -----------------------------------------------------

rec_basic <- recipe(academic_status ~ ., data = academics_train) %>% 
  step_zv(all_predictors()) %>% 
  step_dummy(all_nominal_predictors()) %>% 
  step_nzv(all_predictors()) %>% 
  step_normalize(all_numeric_predictors())

rec_basic %>% prep() %>% bake(new_data = NULL)

save(rec_basic, file = "recipes/rec_basic.rda")


# Simple Recipe Tree ------------------------------------------------------

rec_basic_tree <- recipe(academic_status ~ ., data = academics_train) %>% 
  step_zv(all_predictors()) %>% 
  step_dummy(all_nominal_predictors(), one_hot = TRUE) %>% 
  step_nzv(all_predictors())

rec_basic_tree %>% prep() %>% bake(new_data = NULL)

save(rec_basic_tree, file = "recipes/rec_basic_tree.rda")
