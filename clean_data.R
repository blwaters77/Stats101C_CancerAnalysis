# ==============================================================================
# Data Cleaning Script for Skin Cancer Dataset
# ==============================================================================
# This script performs comprehensive data cleaning including:
# - Variable removal
# - Missing value imputation (median for numeric, KNN for categorical)
# - Encoding (ordinal for frequency variables, one-hot for nominal)
# - Interaction term creation
#
# Usage:
#   source("clean_data.R")
#   cleaned_data <- clean_skin_cancer_data(train, test)
#   train_clean <- cleaned_data$train
#   test_clean <- cleaned_data$test
# ==============================================================================

clean_skin_cancer_data <- function(train, test) {
  # ============================================================================
  # Step 1: Remove Noisy Variables
  # ============================================================================
  vars_to_remove <- c(
    "monthly_screen_time_minutes",
    "preferred_shoe_type",
    "years_lived_at_address",
    "participates_outdoor_sports",
    "uses_smartwatch",
    "favorite_cuisine",
    "desk_height_cm",
    "zip_code_last_digit",
    "vitamin_d_supplement",
    "commute_minutes",
    "music_genre",
    "phone_brand",
    "favorite_color",
    "pets",
    "exercise_freq_per_week",
    "access_to_nude_beach",
    "distance_from_beach_km",
    "outdoor_job",
    "education",
    "urban_rural",
    "occupation",
    "residence_lon",
    "residence_lat",
    "near_high_power_cables",
    "sunscreen_brand",
    "sunscreen_type"
  )
  
  train <- train[, !names(train) %in% vars_to_remove]
  test <- test[, !names(test) %in% vars_to_remove]
  
  # ============================================================================
  # Step 2: Impute Missing Values in Numeric Variables (Median)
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
  # Step 3: Impute Missing Values in Categorical Variables (KNN)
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
  
  # KNN imputation function for categorical variables
  impute_categorical_knn <- function(data_train, data_test, var_name, k = 10) {
    train_missing <- sum(is.na(data_train[[var_name]]))
    test_missing <- sum(is.na(data_test[[var_name]]))
    
    if(train_missing == 0 && test_missing == 0) {
      return(list(train = data_train, test = data_test))
    }
    
    # Get numeric variables for distance calculation
    numeric_vars <- names(data_train)[sapply(data_train, is.numeric) & 
                                       names(data_train) != "X" & 
                                       names(data_train) != "Cancer"]
    
    if(length(numeric_vars) == 0) {
      # If no numeric variables, use mode imputation
      mode_val <- get_mode(data_train[[var_name]])
      data_train[[var_name]][is.na(data_train[[var_name]])] <- mode_val
      data_test[[var_name]][is.na(data_test[[var_name]])] <- mode_val
      return(list(train = data_train, test = data_test))
    }
    
    # Prepare data for distance calculation
    train_numeric <- data_train[, numeric_vars, drop = FALSE]
    test_numeric <- data_test[, numeric_vars, drop = FALSE]
    
    # Standardize numeric variables
    train_numeric_scaled <- scale(train_numeric)
    test_numeric_scaled <- scale(test_numeric, 
                                 center = attr(train_numeric_scaled, "scaled:center"),
                                 scale = attr(train_numeric_scaled, "scaled:scale"))
    
    # Handle any remaining NA in scaled data
    train_numeric_scaled[is.na(train_numeric_scaled)] <- 0
    test_numeric_scaled[is.na(test_numeric_scaled)] <- 0
    
    # Impute training set
    if(train_missing > 0) {
      train_missing_idx <- which(is.na(data_train[[var_name]]))
      for(idx in train_missing_idx) {
        point_vector <- train_numeric_scaled[idx, , drop = FALSE]
        other_points <- train_numeric_scaled[-idx, , drop = FALSE]
        diff_matrix <- sweep(other_points, 2, point_vector, "-")
        distances <- sqrt(rowSums(diff_matrix^2))
        
        k_nearest <- order(distances)[seq_len(min(k, length(distances)))]
        neighbor_values <- data_train[[var_name]][-idx][k_nearest]
        neighbor_values <- neighbor_values[!is.na(neighbor_values)]
        
        if(length(neighbor_values) > 0) {
          data_train[[var_name]][idx] <- get_mode(neighbor_values)
        } else {
          data_train[[var_name]][idx] <- get_mode(data_train[[var_name]])
        }
      }
    }
    
    # Impute test set (using training set as reference)
    if(test_missing > 0) {
      test_missing_idx <- which(is.na(data_test[[var_name]]))
      for(idx in test_missing_idx) {
        test_point <- test_numeric_scaled[idx, , drop = FALSE]
        diff_matrix <- sweep(train_numeric_scaled, 2, test_point, "-")
        distances <- sqrt(rowSums(diff_matrix^2))
        
        k_nearest <- order(distances)[seq_len(min(k, length(distances)))]
        neighbor_values <- data_train[[var_name]][k_nearest]
        neighbor_values <- neighbor_values[!is.na(neighbor_values)]
        
        if(length(neighbor_values) > 0) {
          data_test[[var_name]][idx] <- get_mode(neighbor_values)
        } else {
          data_test[[var_name]][idx] <- get_mode(data_train[[var_name]])
        }
      }
    }
    
    return(list(train = data_train, test = data_test))
  }
  
  # Apply KNN imputation to each categorical variable
  for(var in cat_var_names) {
    train_missing_before <- sum(is.na(train[[var]]))
    test_missing_before <- sum(is.na(test[[var]]))
    
    if(train_missing_before > 0 || test_missing_before > 0) {
      result <- impute_categorical_knn(train, test, var, k = 10)
      train <- result$train
      test <- result$test
    }
  }
  
  # ============================================================================
  # Step 4: Encode Categorical Variables
  # ============================================================================
  categorical_vars <- sapply(train, function(x) is.character(x) | is.factor(x))
  cat_var_names <- names(train)[categorical_vars & names(train) != "Cancer"]
  
  # Define ordinal frequency encoding
  frequency_levels <- c("Never" = 0, "Rarely" = 1, "Sometimes" = 2, "Often" = 3, "Always" = 4)
  
  # Function to check if a variable has frequency levels
  has_frequency_levels <- function(var_values) {
    unique_vals <- unique(var_values[!is.na(var_values)])
    freq_vals <- names(frequency_levels)
    all(unique_vals %in% freq_vals) && length(unique_vals) > 0
  }
  
  # Separate ordinal frequency variables from other categorical variables
  ordinal_vars <- c()
  nominal_vars <- c()
  
  for(var in cat_var_names) {
    if(has_frequency_levels(train[[var]])) {
      ordinal_vars <- c(ordinal_vars, var)
    } else {
      nominal_vars <- c(nominal_vars, var)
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
  
  # Function to create dummy variables for nominal variables
  create_dummy_vars <- function(var_values, var_name, all_levels) {
    dummy_df <- data.frame(row.names = seq_along(var_values))
    
    for(level in all_levels) {
      col_name <- paste0(var_name, "_", gsub(" ", "_", gsub("[^A-Za-z0-9_]", "_", level)))
      dummy_df[[col_name]] <- as.numeric(var_values == level)
    }
    
    return(dummy_df)
  }
  
  # Process nominal categorical variables with one-hot encoding
  train_dummy_list <- list()
  test_dummy_list <- list()
  
  for(var in nominal_vars) {
    # Get all unique levels from both train and test
    train_levels <- unique(train[[var]])
    test_levels <- unique(test[[var]])
    all_levels <- sort(unique(c(train_levels, test_levels)), na.last = TRUE)
    all_levels <- all_levels[!is.na(all_levels)]
    
    # Replace NA with "Missing" for consistent encoding
    train_var <- as.character(train[[var]])
    train_var[is.na(train_var)] <- "Missing"
    
    test_var <- as.character(test[[var]])
    test_var[is.na(test_var)] <- "Missing"
    
    # Add "Missing" to levels if it doesn't exist
    if(!"Missing" %in% all_levels) {
      all_levels <- c(all_levels, "Missing")
    }
    
    # Create dummy variables
    train_dummy <- create_dummy_vars(train_var, var, all_levels)
    test_dummy <- create_dummy_vars(test_var, var, all_levels)
    
    # Ensure test has same columns as train
    missing_cols <- setdiff(names(train_dummy), names(test_dummy))
    for(col in missing_cols) {
      test_dummy[[col]] <- 0
    }
    test_dummy <- test_dummy[, names(train_dummy), drop = FALSE]
    
    train_dummy_list[[var]] <- train_dummy
    test_dummy_list[[var]] <- test_dummy
  }
  
  # Combine all dummy variables for nominal variables
  if(length(nominal_vars) > 0) {
    train_dummy_all <- do.call(cbind, train_dummy_list)
    test_dummy_all <- do.call(cbind, test_dummy_list)
    
    # Remove original nominal categorical variables and add dummy variables
    train_numeric <- train[, !names(train) %in% nominal_vars, drop = FALSE]
    test_numeric <- test[, !names(test) %in% nominal_vars, drop = FALSE]
    
    train <- cbind(train_numeric, train_dummy_all)
    test <- cbind(test_numeric, test_dummy_all)
  }
  
  # ============================================================================
  # Step 5: Create Interaction Terms
  # ============================================================================
  
  # 1. UV exposure * Sunscreen frequency
  if("avg_daily_uv" %in% names(train) && "sunscreen_freq" %in% names(train)) {
    train$uv_sunscreen_interaction <- train$avg_daily_uv * train$sunscreen_freq
    test$uv_sunscreen_interaction <- test$avg_daily_uv * test$sunscreen_freq
  }
  
  # 2. Age * Sunburns
  if("age" %in% names(train) && "sunburns_last_year" %in% names(train)) {
    train$age_sunburns_interaction <- train$age * train$sunburns_last_year
    test$age_sunburns_interaction <- test$age * test$sunburns_last_year
  }
  
  # 3. Lesion size * Number of lesions
  if("lesion_size_mm" %in% names(train) && "number_of_lesions" %in% names(train)) {
    train$lesion_size_count_interaction <- train$lesion_size_mm * train$number_of_lesions
    test$lesion_size_count_interaction <- test$lesion_size_mm * test$number_of_lesions
  }
  
  # 4. UV exposure * Hat use
  if("avg_daily_uv" %in% names(train) && "hat_use" %in% names(train)) {
    train$uv_hat_interaction <- train$avg_daily_uv * train$hat_use
    test$uv_hat_interaction <- test$avg_daily_uv * test$hat_use
  }
  
  # 5. Age * BMI
  if("age" %in% names(train) && "BMI" %in% names(train)) {
    train$age_bmi_interaction <- train$age * train$BMI
    test$age_bmi_interaction <- test$age * test$BMI
  }
  
  # ============================================================================
  # Return cleaned datasets
  # ============================================================================
  return(list(train = train, test = test))
}

