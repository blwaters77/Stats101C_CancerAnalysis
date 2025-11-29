# Critical Errors in Random Forest Implementation

## Executive Summary
Your Random Forest models are achieving ~60% accuracy or less likely due to several critical errors. The target classes are roughly balanced (47.7% Benign, 52.3% Malignant), so 60% is only slightly better than random guessing.

---

## 🚨 CRITICAL ERROR #1: Missing Variable Definition
**Location:** `random_forest_models.Rmd:233`

```r
submission_class_opt <- data.frame(
  ID = submission_id,  # ❌ submission_id is NEVER DEFINED
  Cancer = test_pred_opt
)
```

**Impact:** This script will crash when creating the submission file.

**Fix:** Define submission_id before use:
```r
submission_id <- test_raw$X  # or 1:nrow(test_raw) if no ID column
```

---

## 🚨 CRITICAL ERROR #2: No Validation Set - Training on Full Data
**Location:** Both `random_forest_models.Rmd` and `random_forest_rf_cleaning.Rmd`

**Problem:** You're evaluating model performance ONLY on the training data itself:

```r
# Line 103-104: Predicting on the SAME data used for training!
train_pred <- predict(rf_model, X_train, type = "response")
train_pred_proba <- predict(rf_model, X_train, type = "prob")
```

**Why This is Bad:**
- Training accuracy is meaningless - it just shows the model memorized the training data
- OOB (Out-of-Bag) error is better but still optimistic
- You have NO idea what the actual test performance will be
- 60% test accuracy suggests severe overfitting

**Fix:** Use proper cross-validation to estimate true performance:
```r
# Create train/validation split
set.seed(42)
train_idx <- createDataPartition(y_train, p = 0.8, list = FALSE)
X_train_split <- X_train[train_idx, ]
y_train_split <- y_train[train_idx]
X_val <- X_train[-train_idx, ]
y_val <- y_train[-train_idx]

# Train on training split
rf_model <- randomForest(x = X_train_split, y = y_train_split, ...)

# Evaluate on validation set
val_pred <- predict(rf_model, X_val)
val_accuracy <- mean(val_pred == y_val)  # This is your TRUE accuracy estimate
```

---

## 🚨 CRITICAL ERROR #3: Removing Potentially Important Variables
**Location:** Both cleaning scripts - Lines 21-48

You're removing 26 variables upfront, including several that are HIGHLY RELEVANT for skin cancer prediction:

**Removed variables that are likely IMPORTANT:**
- `outdoor_job` - Direct UV exposure predictor
- `distance_from_beach_km` - Sun exposure proxy
- `access_to_nude_beach` - High UV exposure
- `education` - Health awareness correlation
- `urban_rural` - UV exposure patterns differ
- `sunscreen_type` - Physical vs chemical matters
- `sunscreen_brand` - Quality/effectiveness varies
- `vitamin_d_supplement` - Health consciousness indicator
- `participates_outdoor_sports` - UV exposure
- `exercise_freq_per_week` - Outdoor activity proxy

**Why This is Bad:**
Random Forest can handle many features and will automatically determine importance. By removing features upfront based on assumptions, you're preventing the model from learning potentially important patterns.

**Fix:** DON'T remove features upfront. Let the Random Forest determine importance. Only remove truly irrelevant features like:
- `preferred_shoe_type`
- `favorite_color`
- `phone_brand`
- `music_genre`
- `favorite_cuisine`

---

## ⚠️ CRITICAL ERROR #4: Feature Selection on Full Training Data
**Location:** `random_forest_models.Rmd:136-143`

```r
# Line 136: Selecting top 20 features based on full training set
top_20_features <- head(imp_df[order(-imp_df$MeanDecreaseGini), ], 20)$Variable

# Then using SAME data to evaluate
X_train_reduced <- X_train[, top_20_features]
```

**Problem:** This is classic **data leakage**:
1. You use ALL training data to determine feature importance
2. You select features based on this importance
3. You train a new model with these features on the SAME data
4. This creates overfitting to training data patterns

**Fix:** Feature selection must be done INSIDE cross-validation:
```r
# Wrong (current approach):
# 1. Train on all data → get importance
# 2. Select features based on all data
# 3. Train new model on same data

# Correct approach:
# For each CV fold:
#   1. Train on fold's training data → get importance
#   2. Select features based on fold's data ONLY
#   3. Evaluate on fold's validation data
```

---

## ⚠️ ERROR #5: Not Checking Feature Alignment Between Train/Test
**Location:** Both cleaning scripts

**Problem:** After all transformations, you don't verify that:
1. Train and test have the EXACT same features in the SAME order
2. Factor levels in test are subset of train (handled partially in clean_data_rf.R)
3. Numeric ranges are similar between train and test

**Fix:** Add validation checks:
```r
# After cleaning, before modeling:
stopifnot(all(names(X_train) == names(X_test)))
stopifnot(ncol(X_train) == ncol(X_test))
```

---

## ⚠️ ERROR #6: Insufficient Hyperparameter Tuning
**Location:** `random_forest_models.Rmd:152-164`

```r
mtry_tune <- tuneRF(
  x = X_train_reduced,
  y = y_train,
  ntreeTry = 500,
  stepFactor = 1.5,
  improve = 0.01  # Stops too early!
)
```

**Problems:**
- Only tuning `mtry`, not other important parameters
- Using default values that may not be optimal
- `improve = 0.01` threshold is too high (stops tuning prematurely)

**Important RF hyperparameters to tune:**
- `ntree`: Number of trees (you use 500-2000, but haven't optimized)
- `mtry`: Features per split (you tune this, but only roughly)
- `nodesize`: Minimum node size (default may not be optimal)
- `maxnodes`: Maximum terminal nodes (not tuned)
- `sampsize`: Sample size for each tree (not tuned)

---

## 🔥 CRITICAL ERROR #7: Not Handling Class Imbalance Properly
**Data Distribution:**
- Benign: 23,868 (47.7%)
- Malignant: 26,132 (52.3%)

While not severely imbalanced, RF can still benefit from:

```r
rf_model <- randomForest(
  x = X_train,
  y = y_train,
  classwt = c(Benign = 0.52, Malignant = 0.48),  # Inverse of proportions
  # OR
  sampsize = c(23868, 23868)  # Balance samples per tree
)
```

---

## 📊 RECOMMENDED ACTION PLAN

### Immediate Fixes (Will Improve Accuracy):

1. **Stop removing important variables**
   - Keep: outdoor_job, distance_from_beach_km, education, urban_rural, etc.
   - Only remove: favorite_color, phone_brand, music_genre, etc.

2. **Implement proper validation**
   - Use 5-fold or 10-fold cross-validation
   - Report validation accuracy, not training accuracy

3. **Fix the submission_id bug**
   - Define submission_id before creating submission file

### Medium Priority (Further Improvements):

4. **More comprehensive hyperparameter tuning**
   ```r
   # Use caret for grid search
   rf_grid <- expand.grid(
     mtry = c(5, 10, 15, 20, 25, 30)
   )

   ctrl <- trainControl(
     method = "cv",
     number = 5,
     classProbs = TRUE,
     summaryFunction = twoClassSummary
   )

   rf_tuned <- train(
     x = X_train,
     y = y_train,
     method = "rf",
     tuneGrid = rf_grid,
     trControl = ctrl,
     ntree = 1000
   )
   ```

5. **Try different imputation strategies**
   - Your KNN imputation is sophisticated but may introduce noise
   - Try simple median/mode first, compare performance

6. **Feature engineering**
   - Your interaction terms in clean_data.R are good
   - Consider polynomial features for key variables
   - Create UV exposure risk score

### Advanced (Maximum Performance):

7. **Ensemble different approaches**
   - RF with different feature sets
   - RF with different hyperparameters
   - Combine predictions via voting/averaging

8. **Try class weights or balanced sampling**

9. **Check for outliers and handle them**

10. **Consider feature scaling for distance-based features**
    - While RF doesn't require scaling, KNN imputation does

---

## Quick Win: Minimal Changes for Better Results

**Create this new file:** `clean_data_minimal.R`

```r
clean_skin_cancer_data_minimal <- function(train, test) {
  # Only remove TRULY irrelevant features
  vars_to_remove <- c(
    "preferred_shoe_type",
    "favorite_color",
    "phone_brand",
    "music_genre",
    "favorite_cuisine",
    "desk_height_cm",
    "zip_code_last_digit",
    "monthly_screen_time_minutes",
    "uses_smartwatch",
    "years_lived_at_address",
    "commute_minutes",
    "near_high_power_cables"  # Unless you believe in power cable cancer myths
  )

  train <- train[, !names(train) %in% vars_to_remove]
  test <- test[, !names(test) %in% vars_to_remove]

  # Simple median imputation for numeric
  numeric_vars <- names(train)[sapply(train, is.numeric) &
                                names(train) != "Cancer" &
                                names(train) != "X"]
  for(var in numeric_vars) {
    med <- median(train[[var]], na.rm = TRUE)
    train[[var]][is.na(train[[var]])] <- med
    test[[var]][is.na(test[[var]])] <- med
  }

  # Simple mode imputation for categorical
  get_mode <- function(x) {
    ux <- unique(x[!is.na(x)])
    ux[which.max(tabulate(match(x, ux)))]
  }

  cat_vars <- names(train)[sapply(train, function(x) is.character(x) | is.factor(x)) &
                            names(train) != "Cancer"]
  for(var in cat_vars) {
    mode_val <- get_mode(train[[var]])
    train[[var]][is.na(train[[var]])] <- mode_val
    test[[var]][is.na(test[[var]])] <- mode_val

    # Convert to factor
    train[[var]] <- as.factor(train[[var]])
    test[[var]] <- factor(test[[var]], levels = levels(train[[var]]))
  }

  return(list(train = train, test = test))
}
```

**Then use proper validation:**

```r
# Load and clean with minimal removal
cleaned <- clean_skin_cancer_data_minimal(train_raw, test_raw)
train <- cleaned$train
test <- cleaned$test

# Prepare data
y_train <- as.factor(train$Cancer)
X_train <- train[, !names(train) %in% c("Cancer", "X")]
X_test <- test[, !names(test) %in% c("X")]

# CREATE VALIDATION SPLIT (THIS IS CRITICAL!)
set.seed(42)
train_idx <- sample(1:nrow(X_train), size = 0.8 * nrow(X_train))
X_train_split <- X_train[train_idx, ]
y_train_split <- y_train[train_idx]
X_val <- X_train[-train_idx, ]
y_val <- y_train[-train_idx]

# Train on 80% of data
rf_model <- randomForest(
  x = X_train_split,
  y = y_train_split,
  ntree = 1000,
  mtry = sqrt(ncol(X_train_split)),
  importance = TRUE
)

# Evaluate on validation set (20% holdout)
val_pred <- predict(rf_model, X_val)
val_accuracy <- mean(val_pred == y_val)

cat("Validation Accuracy:", val_accuracy, "\n")
cat("This is your REAL accuracy estimate!\n")

# If validation accuracy is good, retrain on ALL data for final predictions
if(val_accuracy > 0.65) {  # If better than 65%
  rf_final <- randomForest(
    x = X_train,
    y = y_train,
    ntree = 1000,
    mtry = sqrt(ncol(X_train))
  )

  # Make final predictions
  test_pred <- predict(rf_final, X_test)

  # Create submission
  submission <- data.frame(
    ID = test_raw$X,  # FIX: Define ID properly
    Cancer = test_pred
  )

  write.csv(submission, "submission_fixed.csv", row.names = FALSE)
}
```

---

## Expected Outcome

After implementing these fixes, you should see:
- **Validation accuracy: 70-80%** (more realistic estimate)
- **Test accuracy: 70-80%** (if you don't overfit)
- Current 60% suggests you're close to random guessing

The main issues are:
1. ❌ Evaluating on training data (not validation data)
2. ❌ Removing too many potentially useful features
3. ❌ Feature selection with data leakage
4. ❌ Not using proper validation

Fix these and you'll see significant improvement!
