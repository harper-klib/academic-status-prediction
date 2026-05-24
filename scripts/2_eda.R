# Predicting Student's Academic Completion
# Data Science 3 with R (STAT 301-3)
# EDA

# load packages
library(tidyverse)
library(naniar)

# load data
load("data/clean/academics_train.rda")


# Explore outcome variable ------------------------------------------------
ggplot(academics_train, aes(x = academic_status)) +
  geom_bar()

academics_train |>
  count(academic_status)

# A bit of an imbalance in the outcome variable, with 1767 "graduate" observations
# and 1136 "dropout" observations, but it's not significant enough of a difference
# that we need to upsample or downsample. 


# Skim ----------------------------------------------------
skimr::skim(academics_train)
# Currently 19 factor variables and 18 numeric

# A few of the factor variables have a large number of levels, so we should keep that
# in mind. Specifically `mothers_qualification`, `fathers_qualification`, `mothers_occupation`
# and `fathers_occupation`. Thanks to initial cleaning, it appears that all the variables that
# should be factors are factors and all those that should be numeric are numeric. 

# Many of the numeric variables are skewed, but for logical reasons. This includes `age_at_enrollment`,
# and almost all the "curricular_units_..." variables. 

# 


# Missingness Check -------------------------------------------------------

gg_miss_var(academics_train)
# No missingness!



# Interactions Check and Variable Exploration -----------------------------

# mothers_qualification and fathers_qualification
ggplot(academics_train, aes(x = mothers_qualification, fill = fathers_qualification)) +
  geom_bar(position = "fill") +
  labs(y = "Proportion")
# based on the graph the qualifications of the mother 
# and father usually appear to be about the same


# mothers_occupation and fathers_occupation
ggplot(academics_train, aes(x = mothers_occupation, fill = fathers_occupation)) +
  geom_bar(position = "fill") +
  labs(y = "Proportion") +
  coord_flip()
# pretty strong positive relationship between mothers occupation
# and fathers occupation

# tuition_fees_up_to_date and debtor
ggplot(academics_train, aes(x = tuition_fees_up_to_date, fill = debtor)) +
  geom_bar(position = "fill") +
  labs(y = "Proportion") 
# not surprisingly, a much greater proportion of people who are not up to date
# on their tution fees are in debt than those who are up to date on their tuition
# fees

# marital_status and age_at_enrollment
ggplot(academics_train, aes(x = marital_status, y = age_at_enrollment)) +
  geom_boxplot()
# as expected, the average and range of ages of those who are single is much 
# lower than all the other marital status categories

# nacionality and international
ggplot(academics_train, aes(x = international, y = nacionality)) +
  geom_boxplot()
# everyone who is not international is a Portugest citizen, and for those who 
# are international, there are a roughly equal number of citizens from each country

# Gender distribution
ggplot(academics_train, aes(x = gender)) +
  geom_bar()
# there are almost twice as many females in the sample as males
