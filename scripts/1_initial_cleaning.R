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

academics_clean <- academics |> 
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
    application_mode = factor(application_mode, ordered = TRUE), 
    application_order = factor(application_order, ordered = TRUE), 
    course = factor(course, ordered = TRUE), 
    daytime_evening_attendance = factor(
      daytime_evening_attendance, 
      levels = c(0, 1), 
      labels = c("evening", "daytime")
    ), 
    previous_qualification = factor(previous_qualification, ordered = TRUE), 
    nacionality = factor(
      nacionality, 
      levels = c(1, 2, 6, 11, 13, 14, 17, 21, 22, 24, 25, 26, 32, 41, 62, 100, 
                 101, 103, 105, 108, 109), 
      labels = c("Portuguese", "German", "Spanish", "Italian", "Dutch", 
                 "English", "Lithuanian", "Angolan", "Cape Verdean", "Guinean", 
                 "Mozambican", "Santomean", "Turkish", "Brazilian", "Romanian", 
                 "Moldova (Republic of)", "Mexican", "Ukrainian", "Russian", 
                 "Cuban", "Colombian")
    ), 
    mothers_qualification = factor(mothers_qualification, ordered = TRUE), 
    fathers_qualification = factor(fathers_qualification, ordered = TRUE),
    mothers_occupation = factor(mothers_occupation, ordered = TRUE), 
    fathers_occupation = factor(fathers_occupation, ordered = TRUE), 
    displaced = factor(
      displaced, 
      levels = c(0, 1), 
      labels = c("no", "yes")
    ), 
    educational_special_needs = factor(
      educational_special_needs, 
      levels = c(0, 1), 
      labels = c("no", "yes")
    ), 
    debtor = factor(
      debtor, 
      levels = c(0, 1), 
      labels = c("no", "yes")
    ), 
    tuition_fees_up_to_date = factor(
      tuition_fees_up_to_date, 
      levels = c(0, 1), 
      labels = c("no", "yes")
    ), 
    gender = factor(
      gender, 
      levels = c(0, 1), 
      labels = c("female", "male")
    ), 
    scholarship_holder = factor(
      scholarship_holder, 
      levels = c(0, 1), 
      labels = c("no", "yes")
    ), 
    international = factor(
      international, 
      levels = c(0, 1), 
      labels = c("no", "yes")
    ), 
    target = as.factor(target)
  ) |> 
  rename(
    academic_status = target # better representative
  )

# getting rid of enrolled observations since only interested in results 
academics_subset <- academics_clean |> 
  filter(academic_status != "Enrolled")

academics_clean <- academics_subset |> 
  mutate(academic_status = fct_drop(academic_status))

# codebook labeling

# application_mode: 
# "1st phase - general contingent", "Ordinance No. 612/93 5", 
# "1st phase - special contingent (Azores Island)", 
# "Holders of other higher courses", "Ordinance No. 854-B/99", 
# "International student (bachelor)", 
# "1st phase - special contingent (Madeira Island)", 
# "2nd phase - general contingent", 
# "3rd phase - general contingent", 
# "Ordinance No. 533-A/99, item b2) (Different Plan)", 
# "Ordinance No. 533-A/99, item b3 (Other Institution)", 
# "Over 23 years old", "Transfer", "Change of course", 
# "Technological specialization diploma holders", 
# "Change of institution/course", "Short cycle diploma holders", 
# "Change of institution/course (International)"

# application_order: 
# "Biofuel Production Technologies", 
# "Animation and Multimedia Design", 
# "Social Service (evening attendance)", "Agronomy", 
# "Communication Design", "Veterinary Nursing", 
# "Informatics Engineering", "Equinculture", "Management", 
# "Social Service", "Tourism", "Nursing", "Oral Hygiene", 
# "Advertising and Marketing Management", 
# "Journalism and Communication", "Basic Education", 
# "Management (evening attendance)"

# previous_qualification: 
# mothers_qualification: 
# mothers_occupation: 
# fathers_occupation: 
# https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success

# save ----
save(academics_clean, file = "data/clean/academics_clean.rda")
