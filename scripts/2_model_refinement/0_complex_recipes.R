# Predicting Student's Academic Completion
# Data Science 3 with R (STAT 301-3)
# Feature Engineered recipes 

library(tidymodels)
library(tidyverse)
library(here)

tidymodels_prefer()

load(here("data/clean/academics_train.rda"))

# other possibilities had too many levels 
# interactions: tuition_fees_up_to_date and debtor, marital_status and age_at_enrollment

# Complex Recipe Basic ----------------------------------------------------
rec_complex <- recipe(academic_status ~ ., data = academics_train) |> 
  step_zv(all_predictors()) |> 
  step_nzv(all_predictors()) |> 
  step_dummy(all_nominal_predictors()) |> 
  step_interact(
    terms = ~ age_at_enrollment:starts_with("marital_status_") +  
      starts_with("tuition_fees_up_to_date_"):starts_with("debtor_")
  ) |>
  step_zv(all_predictors()) |> # added after en model failed 
  step_normalize(all_numeric_predictors(), -all_outcomes())

rec_complex |>  prep() |>  bake(new_data = NULL)

save(rec_complex, file = "recipes/rec_complex.rda")

# since interactions, no complex tree recipe 
