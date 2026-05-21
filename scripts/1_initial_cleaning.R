# Predicting Student's Academic Completion
# Data Science 3 with R (STAT 301-3)
# Read in and clean dataset 

library(tidyverse)
library(janitor)
library(naniar)
library(skimr)

academics <- read_csv("data/students_dropout_academic_success.csv") |>  
  clean_names()

# no missingness issues 
gg_miss_var(academics)

# target needs to be factor
# factor: marital_status
skim_without_charts(academics)

academics |> 
  mutate(
    marital_status = factor(
      marital_status, 
      levels = c(1, 2, 3, 4, 5, 6), 
      labels = c("single", "married", "widower", "divorced", "facto union", "legally separated")
    ), 
    marital_status = fct_relevel(marital_status, "single", "married", "widower", "divorced", "facto union", "legally separated"))
  )
