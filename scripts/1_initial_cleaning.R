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
# factor: 
skim_without_charts(academics)
