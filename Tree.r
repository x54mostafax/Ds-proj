# install.packages(c("dplyr", "rpart", "rpart.plot", "caret"))
library(dplyr)
library(rpart)
library(rpart.plot)
library(caret)

# 1. Load cleaned dataset, prepare Price_Class, and drop original Price
df_clean <- read.csv("Codes/House_Price.csv", stringsAsFactors = TRUE)
df_clean$Price <- as.numeric(df_clean$Price)
df_clean$Condition <- as.factor(df_clean$Condition)

# Use quartiles (0, 0.25, 0.75, 1) to define Low, Medium, and High price classes
cutoffs <- quantile(df_clean$Price, probs = c(0, 1/4, 3/4, 1), na.rm = TRUE)

df_tree <- df_clean %>%
  mutate(
    Price_Class = cut(
      Price,
      breaks = cutoffs,
      labels = c("Low", "Medium", "High"),
      include.lowest = TRUE
    )
  ) %>%
  select(-Price) %>%
  filter(!is.na(Price_Class))

df_tree$Price_Class <- factor(df_tree$Price_Class, levels = c("Low", "Medium", "High"))

# 2. Split data into 80% training and 20% testing sets
set.seed(42)
train_idx  <- createDataPartition(df_tree$Price_Class, p = 0.8, list = FALSE)
train_data <- df_tree[train_idx, , drop = FALSE]
test_data  <- df_tree[-train_idx, , drop = FALSE]

# 3. Train classification tree on the training set only
tree_model <- rpart(
  Price_Class ~ .,
  data = train_data,
  method = "class",
  control = rpart.control(cp = 0.01, maxdepth = 6, minbucket = 20)
)

# 4. Plot the tree and save a high-resolution PNG
rpart.plot(
  tree_model,
  type = 2,
  extra = 104,
  fallen.leaves = TRUE,
  main = "Decision Tree for House Price Classification"
)

png("decision_tree.png", width = 1400, height = 900, res = 150)
rpart.plot(
  tree_model,
  type = 2,
  extra = 104,
  fallen.leaves = TRUE,
  main = "Decision Tree for House Price Classification"
)
dev.off()

# 5. Predict on test data and evaluate performance
predictions <- predict(tree_model, newdata = test_data, type = "class")
predictions <- factor(predictions, levels = levels(test_data$Price_Class))

conf_matrix <- confusionMatrix(predictions, test_data$Price_Class)
print(conf_matrix)

# Compute class-level error rates from the confusion matrix
cm_table <- table(Actual = test_data$Price_Class, Predicted = predictions)
class_error <- 1 - (diag(cm_table) / rowSums(cm_table))
cat("\nClass Error Rate:\n")
print(round(class_error, 4))
