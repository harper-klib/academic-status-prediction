# Predicting Student's Academic Completion
# Data Science 3 with R (STAT 301-3)
# Data splits and CV 

# load packages ----
library(tidyverse)
library(tidymodels)
library(here)

# handle common conflicts
tidymodels_prefer()

# load data ----
load(here("data", "clean", "academics_clean.rda"))

# train/test split ----
set.seed(13)

# large dataset so prop = 0.8
academics_split <- initial_split(academics_clean, prop = 0.80, strata = academic_status)
academics_train <- training(academics_split)
academics_test <- testing(academics_split)

nrow(academics_clean) # 3630
nrow(academics_train) # 2903 
0.8 * nrow(academics_clean) # 2904
# so all good

# folds ----
academics_fold <- vfold_cv(academics_train, v = 5, repeats = 3, strata = academic_status)

# save ----
save(academics_train, file = "data/clean/academics_train.rda")
save(academics_test, file = "data/clean/academics_test.rda") 
save(academics_fold, file = "data/clean/academics_fold.rda")
