# ==============================================================================
# Data Cleaning Script for Skin Cancer Dataset - Random Forest Specific
# ==============================================================================
# This script performs data cleaning optimized for Random Forest models:
# - Variable removal
# - Missing value imputation (median for numeric, mode for categorical)
# - Log transform income
# - Keep categorical variables as factors (RF handles these natively)
# - Encode ordinal frequency variables as numeric
# - NO interaction terms (RF learns these automatically)
# - NO one-hot encoding (RF handles factors directly)
#
# Usage:
#   source("clean_data_rf.R")
#   cleaned_data <- clean_skin_cancer_data_rf(train, test)
#   train_clean <- cleaned_data$train
#   test_clean <- cleaned_data$test
# ==============================================================================

clean_skin_cancer_data_rf <- function(train, test) {
  # ============================================================================
  # Step 1: Remove Truly Irrelevant Variables Only
  # ============================================================================
  # IMPORTANT: Only remove variables that are genuinely irrelevant to skin cancer
  # Let Random Forest determine feature importance - don't remove potentially useful features
  vars_to_remove <- c(
    # Truly irrelevant lifestyle/preference variables
    "monthly_screen_time_minutes",
    "preferred_shoe_type",
    "years_lived_at_address",
    "uses_smartwatch",
    "favorite_cuisine",
    "desk_height_cm",
    "zip_code_last_digit",
    "commute_minutes",
    "music_genre",
    "phone_brand",
    "favorite_color",
    "pets",
    "near_high_power_cables"
    # KEEPING these potentially important variables:
    # - outdoor_job: Direct UV exposure indicator
    # - distance_from_beach_km: Sun exposure proxy
    # - access_to_nude_beach: High UV exposure indicator
    # - education: Health awareness/screening correlation
    # - urban_rural: UV exposure patterns differ
    # - occupation: Job-related sun exposure
    # - residence_lat/lon: Geographic UV intensity
    # - sunscreen_brand/type: Protection effectiveness varies
    # - vitamin_d_supplement: Health consciousness indicator
    # - participates_outdoor_sports: UV exposure indicator
    # - exercise_freq_per_week: Outdoor activity proxy
  )
  
  train <- train[, !names(train) %in% vars_to_remove]
  test <- test[, !names(test) %in% vars_to_remove]
  
  # ============================================================================
  # Step 2: Log Transform Income
  # ============================================================================
  if("income" %in% names(train)) {
    # Add small constant to handle zeros/negatives if any
    train$income <- log1p(train$income)  # log1p(x) = log(1+x), handles zeros
    test$income <- log1p(test$income)
  }
  
  # ============================================================================
  # Step 3: Impute Missing Values in Numeric Variables (Median)
  # ============================================================================
  numeric_vars <- sapply(train, is.numeric)
  numeric_var_names <- names(train)[numeric_vars & names(train) != "Cancer" & names(train) != "X"]
  
  for(var in numeric_var_names) {
    train_missing <- sum(is.na(train[[var]]))
    test_missing <- sum(is.na(test[[var]]))
    
    if(train_missing > 0 || test_missing > 0) {
      # Calculate median from training set (to avoid data leakage)
      median_value <- median(train[[var]], na.rm = TRUE)
      
      # Impute in training set
      train[[var]][is.na(train[[var]])] <- median_value
      
      # Impute in test set using same median value
      test[[var]][is.na(test[[var]])] <- median_value
      
      # Verify no missing values remain
      train_missing_after <- sum(is.na(train[[var]]))
      test_missing_after <- sum(is.na(test[[var]]))
      
      if(train_missing_after > 0 || test_missing_after > 0) {
        warning(paste("Warning: Still have missing values in", var, 
                     "- Train:", train_missing_after, "Test:", test_missing_after))
      }
    }
  }
  
  # ============================================================================
  # Step 4: Impute Missing Values in Categorical Variables (Mode)
  # ============================================================================
  categorical_vars <- sapply(train, function(x) is.character(x) | is.factor(x))
  cat_var_names <- names(train)[categorical_vars & names(train) != "Cancer"]
  
  # Helper function to get mode
  get_mode <- function(x) {
    x <- x[!is.na(x)]
    if(length(x) == 0) return(NA)
    ux <- unique(x)
    ux[which.max(tabulate(match(x, ux)))]
  }
  
  # Impute categorical variables with mode
  for(var in cat_var_names) {
    train_missing <- sum(is.na(train[[var]]))
    test_missing <- sum(is.na(test[[var]]))
    
    if(train_missing > 0 || test_missing > 0) {
      # Calculate mode from training set
      mode_value <- get_mode(train[[var]])
      
      # If mode is NA, use first non-NA value or create "Missing" category
      if(is.na(mode_value)) {
        mode_value <- "Missing"
      }
      
      # Impute in training set
      train[[var]][is.na(train[[var]])] <- mode_value
      
      # Impute in test set using same mode value
      test[[var]][is.na(test[[var]])] <- mode_value
    }
  }
  
  # ============================================================================
  # Step 5: Encode Ordinal Frequency Variables as Numeric
  # ============================================================================
  # Define ordinal frequency encoding
  frequency_levels <- c("Never" = 0, "Rarely" = 1, "Sometimes" = 2, "Often" = 3, "Always" = 4)
  
  # Function to check if a variable has frequency levels
  has_frequency_levels <- function(var_values) {
    unique_vals <- unique(var_values[!is.na(var_values)])
    freq_vals <- names(frequency_levels)
    all(unique_vals %in% freq_vals) && length(unique_vals) > 0
  }
  
  # Find ordinal frequency variables
  ordinal_vars <- c()
  for(var in cat_var_names) {
    if(has_frequency_levels(train[[var]])) {
      ordinal_vars <- c(ordinal_vars, var)
    }
  }
  
  # Encode ordinal frequency variables as numeric
  for(var in ordinal_vars) {
    train_var <- as.character(train[[var]])
    train_encoded <- frequency_levels[train_var]
    train[[var]] <- as.numeric(train_encoded)
    
    test_var <- as.character(test[[var]])
    test_encoded <- frequency_levels[test_var]
    test[[var]] <- as.numeric(test_encoded)
  }
  
  # ============================================================================
  # Step 6: Convert Remaining Categorical Variables to Factors
  # ============================================================================
  # Convert remaining categorical variables to factors (RF handles these natively)
  categorical_vars <- sapply(train, function(x) is.character(x) | is.factor(x))
  cat_var_names <- names(train)[categorical_vars & names(train) != "Cancer"]
  
  for(var in cat_var_names) {
    # Convert to factor, ensuring test has same levels as train
    train[[var]] <- as.factor(train[[var]])
    train_levels <- levels(train[[var]])
    
    # Convert test to factor with same levels as train
    test[[var]] <- factor(test[[var]], levels = train_levels)
    
    # Handle any levels in test that don't exist in train (set to NA, then impute with mode)
    if(any(is.na(test[[var]]))) {
      mode_val <- get_mode(train[[var]])
      test[[var]][is.na(test[[var]])] <- mode_val
    }
  }
  
  # ============================================================================
  # Return cleaned datasets
  # ============================================================================
  return(list(train = train, test = test))
}

