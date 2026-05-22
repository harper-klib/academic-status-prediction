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
# looking at og source to factor appropriate vars 
skim_without_charts(academics)

academics |> 
  mutate(
    marital_status = factor(
      marital_status, 
      levels = c(1, 2, 3, 4, 5, 6), 
      labels = c("single", "married", "widower", "divorced", "facto union", 
                 "legally separated")
    ), 
    marital_status = fct_relevel(marital_status, 
                                 "single", "married", "widower", "divorced", 
                                 "facto union", "legally separated"), 
    application_mode = factor(
      application_mode, 
      levels = c(1, 2, 5, 7, 10, 15, 16, 17, 18, 26, 27, 39, 42, 43, 44, 51, 
                 53, 57), 
      labels = c("1st phase - general contingent", "Ordinance No. 612/93 5", 
                 "1st phase - special contingent (Azores Island)", 
                 "Holders of other higher courses", "Ordinance No. 854-B/99", 
                 "International student (bachelor)", 
                 "1st phase - special contingent (Madeira Island)", 
                 "2nd phase - general contingent", 
                 "3rd phase - general contingent", 
                 "Ordinance No. 533-A/99, item b2) (Different Plan)", 
                 "Ordinance No. 533-A/99, item b3 (Other Institution)", 
                 "Over 23 years old", "Transfer", "Change of course", 
                 "Technological specialization diploma holders", 
                 "Change of institution/course", "Short cycle diploma holders", 
                 "Change of institution/course (International)")
    ), 
    application_order = factor(application_order, ordered = TRUE), 
    course = factor(
      course, 
      levels = c(33, 171, 8014, 9003, 9070, 9085, 9119, 9130, 9147, 9238, 9254, 
                 9500, 9556, 9670, 9773, 9853, 9991), 
      labels = c("Biofuel Production Technologies", 
                 "Animation and Multimedia Design", 
                 "Social Service (evening attendance)", "Agronomy", 
                 "Communication Design", "Veterinary Nursing", 
                 "Informatics Engineering", "Equinculture", "Management", 
                 "Social Service", "Tourism", "Nursing", "Oral Hygiene", 
                 "Advertising and Marketing Management", 
                 "Journalism and Communication", "Basic Education", 
                 "Management (evening attendance)")
    ), 
    daytime_evening_attendance = factor(
      daytime_evening_attendance, 
      levels = c(0, 1), 
      labels = c("evening", "daytime", "widower", "divorced", "facto union", 
                 "legally separated")
    )
  )
