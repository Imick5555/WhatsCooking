library(jsonlite)
library(readr)
library(dplyr)
library(tidymodels)
library(textrecipes)
library(ranger)
library(vroom)

sloop::s3_get_method("fit", "workflow")
methods("fit")
packageVersion("workflows")



# -----------------------------
# Load data
# -----------------------------
trainSet <- read_file("C:\\Users\\Isaac\\OneDrive\\Documents\\fall 2025 semester\\STAT 348\\WhatsCooking\\train.json") |> fromJSON()
testSet  <- read_file("C:\\Users\\Isaac\\OneDrive\\Documents\\fall 2025 semester\\STAT 348\\WhatsCooking\\test.json")  |> fromJSON()

# -----------------------------
# Collapse ingredient lists
# -----------------------------
train_collapsed <- trainSet %>%
  mutate(ingredients_text = sapply(ingredients, function(x) paste(tolower(x), collapse = " "))) %>%
  select(id, cuisine, ingredients_text)

test_collapsed <- testSet %>%
  mutate(ingredients_text = sapply(ingredients, function(x) paste(tolower(x), collapse = " "))) %>%
  select(id, ingredients_text)

# -----------------------------
# Compatible recipe (NO hashing)
# -----------------------------
my_recipe <- recipe(cuisine ~ ingredients_text, data = train_collapsed) %>%
  step_tokenize(ingredients_text) %>%
  step_tokenfilter(ingredients_text, max_tokens = 2000) %>%  # fast vocab restriction
  step_tfidf(ingredients_text)

# -----------------------------
# FAST random forest (no tuning)
# -----------------------------
my_mod <- rand_forest(
  mtry = 50,
  min_n = 2,
  trees = 300   # reduced trees = faster
) %>%
  set_engine("ranger") %>%
  set_mode("classification")

cuisine_wf <- workflow() %>%
  add_recipe(my_recipe) %>%
  add_model(my_mod)

# -----------------------------
# Fit final model (should run in 1–3 minutes)
# -----------------------------
final_wf <- cuisine_wf %>% fit(train_collapsed)

# -----------------------------
# Predict
# -----------------------------
preds <- predict(final_wf, new_data = test_collapsed)

submission <- test_collapsed %>%
  select(id) %>%
  bind_cols(preds) %>%
  rename(cuisine = .pred_class)

vroom_write(submission, "./WhatsCooking.csv", delim = ",")
