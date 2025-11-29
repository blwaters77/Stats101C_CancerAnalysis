# ==============================================================================
# Diagnostic Check for Random Forest Models
# ==============================================================================
# This script checks for critical errors in the current implementation

library(randomForest)
library(caret)

# Load data
train_raw <- read.csv("SkinCancerTrain.csv")
test_raw <- read.csv("SkinCancerTestNoY.csv")

cat("=" , rep("=", 60), "\n", sep="")
cat("DIAGNOSTIC ANALYSIS FOR SKIN CANCER PREDICTION\n")
cat("=", rep("=", 60), "\n\n", sep="")

# ==============================================================================
# 1. Check Target Variable
# ==============================================================================
cat("1. TARGET VARIABLE ANALYSIS\n")
cat("-", rep("-", 60), "\n", sep="")
cat("Unique values:", unique(train_raw$Cancer), "\n")
cat("Distribution:\n")
print(table(train_raw$Cancer))
cat("Class balance:", round(prop.table(table(train_raw$Cancer)) * 100, 2), "%\n")

# Check factor levels
y_train <- as.factor(train_raw$Cancer)
cat("\nFactor levels:", levels(y_train), "\n")
cat("Level encoding: Benign =", as.numeric(y_train[train_raw$Cancer == "Benign"])[1],
    ", Malignant =", as.numeric(y_train[train_raw$Cancer == "Malignant"])[1], "\n\n")

# ==============================================================================
# 2. Check Data Cleaning Impact
# ==============================================================================
cat("2. DATA CLEANING IMPACT\n")
cat("-", rep("-", 60), "\n", sep="")

# Source both cleaning scripts
source("clean_data.R")
source("clean_data_rf.R")

# Clean with both methods
cleaned_v1 <- clean_skin_cancer_data(train_raw, test_raw)
cleaned_v2 <- clean_skin_cancer_data_rf(train_raw, test_raw)

cat("Original dimensions:", dim(train_raw), "\n")
cat("After clean_data.R:", dim(cleaned_v1$train), "\n")
cat("After clean_data_rf.R:", dim(cleaned_v2$train), "\n\n")

# ==============================================================================
# 3. Run Quick Cross-Validation Test with RF
# ==============================================================================
cat("3. CROSS-VALIDATION PERFORMANCE TEST\n")
cat("-", rep("-", 60), "\n", sep="")

# Use RF-optimized cleaning
train_clean <- cleaned_v2$train
y_train <- train_clean$Cancer
X_train <- train_clean[, !names(train_clean) %in% c("Cancer", "X")]

# Convert target to factor
y_train <- as.factor(y_train)

cat("Starting 5-fold cross-validation...\n")
set.seed(42)

# Create 5 folds
folds <- createFolds(y_train, k = 5, list = TRUE, returnTrain = FALSE)

cv_accuracies <- numeric(5)
cv_predictions <- list()

for(i in 1:5) {
  cat("  Fold", i, "...")

  # Split data
  test_idx <- folds[[i]]
  X_train_fold <- X_train[-test_idx, ]
  y_train_fold <- y_train[-test_idx]
  X_val_fold <- X_train[test_idx, ]
  y_val_fold <- y_train[test_idx]

  # Train model (using small ntree for speed)
  rf_fold <- randomForest(
    x = X_train_fold,
    y = y_train_fold,
    ntree = 100,  # Reduced for speed
    mtry = sqrt(ncol(X_train_fold))
  )

  # Predict
  pred_fold <- predict(rf_fold, X_val_fold, type = "response")

  # Calculate accuracy
  cv_accuracies[i] <- mean(pred_fold == y_val_fold)
  cv_predictions[[i]] <- list(true = y_val_fold, pred = pred_fold)

  cat(" Accuracy:", round(cv_accuracies[i], 4), "\n")
}

cat("\n=== CROSS-VALIDATION RESULTS ===\n")
cat("Mean CV Accuracy:", round(mean(cv_accuracies), 4), "\n")
cat("Std Dev:", round(sd(cv_accuracies), 4), "\n")
cat("Min:", round(min(cv_accuracies), 4), "\n")
cat("Max:", round(max(cv_accuracies), 4), "\n\n")

# ==============================================================================
# 4. Check for Common Issues
# ==============================================================================
cat("4. COMMON ISSUES CHECK\n")
cat("-", rep("-", 60), "\n", sep="")

# Check for missing values
cat("Missing values in cleaned training data:\n")
missing_summary <- sapply(X_train, function(x) sum(is.na(x)))
if(sum(missing_summary) > 0) {
  cat("WARNING: Found missing values!\n")
  print(missing_summary[missing_summary > 0])
} else {
  cat("  No missing values found.\n")
}

# Check data types
cat("\nData types in cleaned data:\n")
cat("  Numeric features:", sum(sapply(X_train, is.numeric)), "\n")
cat("  Factor features:", sum(sapply(X_train, is.factor)), "\n")
cat("  Character features:", sum(sapply(X_train, is.character)), "\n")
if(sum(sapply(X_train, is.character)) > 0) {
  cat("  WARNING: Character features found (should be factors or numeric)!\n")
  char_vars <- names(X_train)[sapply(X_train, is.character)]
  cat("  Character variables:", paste(char_vars, collapse=", "), "\n")
}

# Check for constant features
cat("\nChecking for constant/near-constant features...\n")
constant_vars <- sapply(X_train, function(x) {
  if(is.numeric(x)) {
    return(sd(x, na.rm=TRUE) == 0)
  } else {
    return(length(unique(x)) <= 1)
  }
})
if(sum(constant_vars) > 0) {
  cat("  WARNING: Found constant features!\n")
  print(names(X_train)[constant_vars])
} else {
  cat("  No constant features found.\n")
}

cat("\n")
cat("=", rep("=", 60), "\n", sep="")
cat("DIAGNOSTIC COMPLETE\n")
cat("=", rep("=", 60), "\n", sep="")
