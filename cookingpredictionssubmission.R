library(jsonlite)
library(readr)
library(tidytext)
library(tidyr)
library(tidymodels)
library(textrecipes)
library(ranger)
library(dials)
library(vroom)
library(glmnet)
trainSet <- read_file("C:\\Users\\Isaac\\OneDrive\\Documents\\fall 2025 semester\\STAT 348\\WhatsCooking\\train.json") |>
fromJSON()
testSet <- read_file("C:\\Users\\Isaac\\OneDrive\\Documents\\fall 2025 semester\\STAT 348\\WhatsCooking\\test.json") |>
fromJSON()



dim(trainSet)
names(trainSet)
class(trainSet$ingredients)
trainSet$ingredients[[1]]


trainSet <- trainSet %>%
  mutate(ingredients = sapply(ingredients, paste, collapse = " "))

testSet <- testSet %>%
  mutate(ingredients = sapply(ingredients, paste, collapse = " "))

my_recipe <- recipe(cuisine ~ ., data=trainSet) %>%
  update_role(id, new_role = "ID") %>% 
  step_tokenize(ingredients) %>% 
  step_tokenfilter(ingredients, max_tokens = 1500) %>%
  step_tfidf(ingredients)

prepped_recipe <- prep(my_recipe) 
bake(prepped_recipe, new_data=trainSet)


# my_mod <- rand_forest(mtry = tune(),
#                       min_n = tune(),
#                       trees=500) %>%
#   set_engine("ranger") %>%
#   set_mode("classification")

log_reg <- multinom_reg(
  penalty = 0.001,   # tidymodels requires this
  mixture = 1
) %>%
  set_engine("glmnet", lambda = 0.001)

# 
# tuning_grid <- grid_regular(penalty(),
#                                       levels = 5)

cuisine_wf <- workflow() |>
  add_recipe(my_recipe) |>
  add_model(log_reg)

#folds <- vfold_cv(trainSet, v = 3, repeats=1)

#mtry_range <- mtry() %>% finalize(x = trainSet %>% select(-c(cuisine, id)))
# tuning_grid <- grid_regular(mtry(range=c(1,50)),
#                             min_n(),
#                             levels = 2)

# CV_results <- cuisine_wf %>% tune_grid(resamples=folds,
#             grid=tuning_grid,
#             metrics=metric_set(accuracy))

# best_tune <- CV_results |>
#   select_best(metric="accuracy")

final_wf <- cuisine_wf |>
  #finalize_workflow(best_tune)|>
  fit(data = trainSet)

# train_processed <- trainSet %>%
#   group_by(id, cuisine) %>%
#   summarise(ingredients = paste(ingredients, collapse = " "))

# testSet <- testSet %>%
#   mutate(ingredients = sapply(ingredients, paste, collapse = " "))

preds <- predict(final_wf, new_data = testSet)

submission <- testSet %>%
  select(id) %>%
  bind_cols(preds) %>%
  rename(cuisine = .pred_class)


vroom_write(x=submission, file="./WhatsCooking.csv", delim=",")

