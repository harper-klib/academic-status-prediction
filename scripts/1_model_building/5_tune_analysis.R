# Predicting Student's Academic Completion
# Data Science 3 with R (STAT 301-3)
# Tune analysis for model refinement 

# top 4: ensemble, elastic, boosted trees, and mars

# load packages ----
library(tidyverse)
library(tidymodels)

# handle conflicts 
tidymodels_prefer()

# load data ----
load("results/tuned_elastic.rda")
load("results/tuned_bt.rda")
load("results/tuned_mars.rda")

en_param <- autoplot(tuned_elastic, metric = "roc_auc") # specify tuning, better recipe
# so much info 
# from tuning analysis, best trees was 500, not much difference, so will lock 
# greater mtry helps, lower range of 11 
# lower min_n helps
# learn_rate, 0.178 best 
bt_param <- autoplot(tuned_bt, metric = "roc_auc", type = "marginals") 
mars_param <- autoplot(tuned_mars, metric = "roc_auc") # greater model terms for interaction = 2 
# 1 was best for degree of interaction 

# save ----
ggsave(
  filename = "plots/en_param.png", 
  plot = en_param, 
  width = 6, 
  height = 4, 
  units = "in"
)

ggsave(
  filename = "plots/bt_param.png", 
  plot = bt_param, 
  width = 6, 
  height = 4, 
  units = "in"
)

ggsave(
  filename = "plots/mars_param.png", 
  plot = mars_param, 
  width = 6, 
  height = 4, 
  units = "in"
)
