# ==============================================================================
# Advanced Data Cleaning Script for Logistic Regression - Skin Cancer Dataset
# ==============================================================================
# This script performs comprehensive data preprocessing optimized for logistic
# regression including:
# - Variable removal and selection
# - Advanced missing value imputation (missForest)
# - Feature engineering (polynomial, interactions, domain-specific)
# - Encoding (ordinal for frequency variables, one-hot for nominal)
# - Normalization/Scaling
#
# Usage:
#   source("clean_data_logistic.R")
#   cleaned_data <- clean_skin_cancer_logistic(train, test)
#   train_clean <- cleaned_data$train
#   test_clean <- cleaned_data$test
# ==============================================================================

clean_skin_cancer_logistic <- function(train, test,
                                        add_polynomials = TRUE,
                                        add_interactions = TRUE,
                                        add_splines = TRUE,
                                        scale_features = TRUE) {

  # Load required libraries
  if (!requireNamespace("missForest", quietly = TRUE)) {
    stop("Package 'missForest' is required but not installed. Install with: install.packages('missForest')")
  }

  if (add_splines && !requireNamespace("splines", quietly = TRUE)) {
    stop("Package 'splines' is required but not installed. Install with: install.packages('splines')")
  }

  cat("=======================================================================\n")
  cat("Starting Advanced Data Cleaning for Logistic Regression\n")
  cat("=======================================================================\n\n")

  # ============================================================================
  # Step 1: Remove Noisy/Irrelevant Variables
  # ============================================================================
  cat("Step 1: Removing noisy variables...\n")

  vars_to_remove <- c(
    "monthly_screen_time_minutes",
    "preferred_shoe_type",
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
    "occupation",
    "residence_lon",
    "residence_lat",
    "near_high_power_cables",
    "sunscreen_brand",
    "sunscreen_type",
    "skin_photosensitivity"  # Remove entirely as requested
  )

  train <- train[, !names(train) %in% vars_to_remove]
  test <- test[, !names(test) %in% vars_to_remove]

  cat("  Removed", length(vars_to_remove), "variables\n")
  cat("  Training dimensions:", dim(train), "\n")
  cat("  Test dimensions:", dim(test), "\n\n")

  # Convert family_history "Unknown" to NA so missForest can impute it
  if("family_history" %in% names(train)) {
    train_unknown_count <- sum(train$family_history == "Unknown", na.rm = TRUE)
    test_unknown_count <- sum(test$family_history == "Unknown", na.rm = TRUE)
    
    if(train_unknown_count > 0 || test_unknown_count > 0) {
      cat("  Converting family_history 'Unknown' to NA for imputation\n")
      cat("    Train: Converting", train_unknown_count, "values\n")
      cat("    Test: Converting", test_unknown_count, "values\n")
      
      train$family_history[train$family_history == "Unknown"] <- NA
      test$family_history[test$family_history == "Unknown"] <- NA
    }
  }

  # ============================================================================
  # Step 2: Initial Data Type Handling
  # ============================================================================
  cat("Step 2: Handling data types...\n")

  # Identify variable types
  numeric_vars <- sapply(train, is.numeric)
  numeric_var_names <- names(train)[numeric_vars & names(train) != "Cancer" & names(train) != "X"]

  categorical_vars <- sapply(train, function(x) is.character(x) | is.factor(x))
  cat_var_names <- names(train)[categorical_vars & names(train) != "Cancer"]

  cat("  Numeric variables:", length(numeric_var_names), "\n")
  cat("  Categorical variables:", length(cat_var_names), "\n\n")

  # ============================================================================
  # Step 3: Advanced Missing Value Imputation using missForest
  # ============================================================================
  cat("Step 3: Imputing missing values using missForest...\n")

  # Store target variable
  train_target <- train$Cancer
  train_id <- if("X" %in% names(train)) train$X else NULL
  test_id <- if("X" %in% names(test)) test$X else NULL

  # Remove target and ID from imputation
  train_for_impute <- train[, !(names(train) %in% c("Cancer", "X"))]
  test_for_impute <- test[, !(names(test) %in% c("Cancer", "X"))]

  # Check missing data
  train_missing_count <- sum(is.na(train_for_impute))
  test_missing_count <- sum(is.na(test_for_impute))

  cat("  Missing values - Train:", train_missing_count, ", Test:", test_missing_count, "\n")

  # Impute training data separately (no test data leakage)
  if (train_missing_count > 0) {
    # Convert character columns to factors for missForest (training data only)
    char_cols_train <- sapply(train_for_impute, is.character)
    if(any(char_cols_train)) {
      cat("  Converting", sum(char_cols_train), "character columns to factors in training data...\n")
      for(col in names(train_for_impute)[char_cols_train]) {
        train_for_impute[[col]] <- as.factor(train_for_impute[[col]])
      }
    }

    # Perform missForest imputation on training data only
    cat("  Running missForest imputation on training data (this may take a few minutes)...\n")
    set.seed(123)  # Set seed before calling missForest
    imputed_train <- missForest::missForest(train_for_impute,
                                           maxiter = 10, ntree = 100, verbose = FALSE)
    train_imputed <- imputed_train$ximp

    cat("  Training imputation completed\n")
    cat("  Training OOB error:", round(imputed_train$OOBerror, 4), "\n")
  } else {
    cat("  No missing values in training data, skipping training imputation\n")
    train_imputed <- train_for_impute
  }

  # Impute test data separately (no training data leakage)
  if (test_missing_count > 0) {
    # Convert character columns to factors for missForest (test data only)
    char_cols_test <- sapply(test_for_impute, is.character)
    if(any(char_cols_test)) {
      cat("  Converting", sum(char_cols_test), "character columns to factors in test data...\n")
      for(col in names(test_for_impute)[char_cols_test]) {
        test_for_impute[[col]] <- as.factor(test_for_impute[[col]])
      }
    }

    # Perform missForest imputation on test data only
    cat("  Running missForest imputation on test data (this may take a few minutes)...\n")
    set.seed(123)  # Set seed before calling missForest
    imputed_test <- missForest::missForest(test_for_impute,
                                          maxiter = 10, ntree = 100, verbose = FALSE)
    test_imputed <- imputed_test$ximp

    cat("  Test imputation completed\n")
  } else {
    cat("  No missing values in test data, skipping test imputation\n")
    test_imputed <- test_for_impute
  }

  # Add back target and ID
  if (!is.null(train_id)) train_imputed$X <- train_id
  if (!is.null(test_id)) test_imputed$X <- test_id
  train_imputed$Cancer <- train_target

  train <- train_imputed
  test <- test_imputed

  cat("  Missing value imputation completed\n\n")

  # ============================================================================
  # Step 4: Encode Categorical Variables
  # ============================================================================
  cat("Step 4: Encoding categorical variables...\n")

  categorical_vars <- sapply(train, function(x) is.character(x) | is.factor(x))
  cat_var_names <- names(train)[categorical_vars & names(train) != "Cancer"]

  # Define ordinal encodings for various variables
  frequency_levels <- c("Never" = 0, "Rarely" = 1, "Sometimes" = 2, "Often" = 3, "Always" = 4)
  clothing_protection_levels <- c("Low" = 0, "Medium" = 1, "High" = 2)
  family_history_levels <- c("None" = 0, "2nd-degree" = 1, "1st-degree" = 2)
  smoking_status_levels <- c("Never" = 0, "Former" = 1, "Current" = 2)
  tanning_bed_levels <- c("Never" = 0, "Past" = 1, "Occasionally" = 2, "Often" = 3)

  # Function to check if a variable matches specific ordinal levels
  has_frequency_levels <- function(var_values) {
    unique_vals <- unique(var_values[!is.na(var_values)])
    freq_vals <- names(frequency_levels)
    all(unique_vals %in% freq_vals) && length(unique_vals) > 0
  }

  has_clothing_levels <- function(var_values) {
    unique_vals <- unique(var_values[!is.na(var_values)])
    clothing_vals <- names(clothing_protection_levels)
    all(unique_vals %in% clothing_vals) && length(unique_vals) > 0
  }

  has_family_history_levels <- function(var_values) {
    unique_vals <- unique(var_values[!is.na(var_values)])
    family_vals <- names(family_history_levels)
    all(unique_vals %in% family_vals) && length(unique_vals) > 0
  }

  has_smoking_levels <- function(var_values) {
    unique_vals <- unique(var_values[!is.na(var_values)])
    smoking_vals <- names(smoking_status_levels)
    all(unique_vals %in% smoking_vals) && length(unique_vals) > 0
  }

  has_tanning_levels <- function(var_values) {
    unique_vals <- unique(var_values[!is.na(var_values)])
    tanning_vals <- names(tanning_bed_levels)
    all(unique_vals %in% tanning_vals) && length(unique_vals) > 0
  }

  # Separate ordinal from nominal
  ordinal_vars <- c()
  nominal_vars <- c()

  for(var in cat_var_names) {
    # Check for various ordinal encodings
    if(var == "sunscreen_freq" && has_frequency_levels(train[[var]])) {
      ordinal_vars <- c(ordinal_vars, var)
    } else if(var == "clothing_protection" && has_clothing_levels(train[[var]])) {
      ordinal_vars <- c(ordinal_vars, var)
    } else if(var == "family_history" && has_family_history_levels(train[[var]])) {
      ordinal_vars <- c(ordinal_vars, var)
    } else if(var == "smoking_status" && has_smoking_levels(train[[var]])) {
      ordinal_vars <- c(ordinal_vars, var)
    } else if(var == "tanning_bed_use" && has_tanning_levels(train[[var]])) {
      ordinal_vars <- c(ordinal_vars, var)
    } else if(var == "education") {
      # Keep education as nominal (dummy variables)
      nominal_vars <- c(nominal_vars, var)
    } else if(has_frequency_levels(train[[var]])) {
      # Other frequency variables (hat_use, etc.)
      ordinal_vars <- c(ordinal_vars, var)
    } else {
      # All other categorical variables become nominal
      nominal_vars <- c(nominal_vars, var)
    }
  }

  # Encode ordinal variables
  for(var in ordinal_vars) {
    if(var == "sunscreen_freq") {
      train[[var]] <- as.numeric(frequency_levels[as.character(train[[var]])])
      test[[var]] <- as.numeric(frequency_levels[as.character(test[[var]])])
    } else if(var == "clothing_protection") {
      train[[var]] <- as.numeric(clothing_protection_levels[as.character(train[[var]])])
      test[[var]] <- as.numeric(clothing_protection_levels[as.character(test[[var]])])
    } else if(var == "family_history") {
      train[[var]] <- as.numeric(family_history_levels[as.character(train[[var]])])
      test[[var]] <- as.numeric(family_history_levels[as.character(test[[var]])])
    } else if(var == "smoking_status") {
      train[[var]] <- as.numeric(smoking_status_levels[as.character(train[[var]])])
      test[[var]] <- as.numeric(smoking_status_levels[as.character(test[[var]])])
    } else if(var == "tanning_bed_use") {
      train[[var]] <- as.numeric(tanning_bed_levels[as.character(train[[var]])])
      test[[var]] <- as.numeric(tanning_bed_levels[as.character(test[[var]])])
    } else {
      # Other frequency variables
      train[[var]] <- as.numeric(frequency_levels[as.character(train[[var]])])
      test[[var]] <- as.numeric(frequency_levels[as.character(test[[var]])])
    }
  }

  cat("  Encoded", length(ordinal_vars), "ordinal variables\n")

  # One-hot encode nominal variables
  create_dummy_vars <- function(var_values, var_name, all_levels) {
    dummy_df <- data.frame(row.names = seq_along(var_values))
    for(level in all_levels) {
      col_name <- paste0(var_name, "_", gsub(" ", "_", gsub("[^A-Za-z0-9_]", "_", level)))
      dummy_df[[col_name]] <- as.numeric(var_values == level)
    }
    return(dummy_df)
  }

  train_dummy_list <- list()
  test_dummy_list <- list()
  dummy_var_names <- c()  # Track dummy variable names to exclude from scaling

  for(var in nominal_vars) {
    all_levels <- sort(unique(c(unique(train[[var]]), unique(test[[var]]))))
    all_levels <- all_levels[!is.na(all_levels)]

    train_var <- as.character(train[[var]])
    train_var[is.na(train_var)] <- "Missing"
    test_var <- as.character(test[[var]])
    test_var[is.na(test_var)] <- "Missing"

    if(!"Missing" %in% all_levels) all_levels <- c(all_levels, "Missing")

    train_dummy <- create_dummy_vars(train_var, var, all_levels)
    test_dummy <- create_dummy_vars(test_var, var, all_levels)

    # Ensure same columns
    missing_cols <- setdiff(names(train_dummy), names(test_dummy))
    for(col in missing_cols) test_dummy[[col]] <- 0
    test_dummy <- test_dummy[, names(train_dummy), drop = FALSE]

    train_dummy_list[[var]] <- train_dummy
    test_dummy_list[[var]] <- test_dummy
    
    # Track dummy variable names
    dummy_var_names <- c(dummy_var_names, names(train_dummy))
  }

  if(length(nominal_vars) > 0) {
    train_dummy_all <- do.call(cbind, train_dummy_list)
    test_dummy_all <- do.call(cbind, test_dummy_list)

    train_numeric <- train[, !names(train) %in% nominal_vars, drop = FALSE]
    test_numeric <- test[, !names(test) %in% nominal_vars, drop = FALSE]

    train <- cbind(train_numeric, train_dummy_all)
    test <- cbind(test_numeric, test_dummy_all)

    cat("  Created", ncol(train_dummy_all), "dummy variables\n")
  }

  cat("  Categorical encoding completed\n\n")

  # ============================================================================
  # Step 5: Feature Engineering - Polynomial Features
  # ============================================================================
  if (add_polynomials) {
    cat("Step 5: Creating polynomial features...\n")

    # Key variables for polynomial features (based on domain knowledge)
    poly_vars <- c("age", "lesion_size_mm", "number_of_lesions", "avg_daily_uv",
                   "sunburns_last_year", "BMI")
    poly_vars <- poly_vars[poly_vars %in% names(train)]

    for(var in poly_vars) {
      if(var %in% names(train)) {
        # Square term
        train[[paste0(var, "_sq")]] <- train[[var]]^2
        test[[paste0(var, "_sq")]] <- test[[var]]^2

        # Cube term for particularly important variables
        if(var %in% c("age", "lesion_size_mm", "avg_daily_uv")) {
          train[[paste0(var, "_cube")]] <- train[[var]]^3
          test[[paste0(var, "_cube")]] <- test[[var]]^3
        }
      }
    }

    cat("  Created polynomial features for", length(poly_vars), "variables\n\n")
  }

  # ============================================================================
  # Step 6: Feature Engineering - Spline Transformations
  # ============================================================================
  if (add_splines) {
    cat("Step 6: Creating spline transformations...\n")

    spline_vars <- c("age", "lesion_size_mm", "avg_daily_uv")
    spline_vars <- spline_vars[spline_vars %in% names(train)]

    for(var in spline_vars) {
      if(var %in% names(train)) {
        # Natural splines with 3 degrees of freedom
        spline_basis_train <- splines::ns(train[[var]], df = 3)
        spline_basis_test <- splines::ns(test[[var]], df = 3)

        for(i in seq_len(ncol(spline_basis_train))) {
          train[[paste0(var, "_spline", i)]] <- spline_basis_train[, i]
          test[[paste0(var, "_spline", i)]] <- spline_basis_test[, i]
        }
      }
    }

    cat("  Created spline features for", length(spline_vars), "variables\n\n")
  }

  # ============================================================================
  # Step 7: Feature Engineering - Interaction Terms
  # ============================================================================
  if (add_interactions) {
    cat("Step 7: Creating interaction terms...\n")

    interaction_count <- 0

    # 1. UV exposure * Sunscreen frequency
    # Captures how sunscreen use moderates UV exposure risk
    if("avg_daily_uv" %in% names(train) && "sunscreen_freq" %in% names(train)) {
      train$uv_sunscreen_interaction <- train$avg_daily_uv * train$sunscreen_freq
      test$uv_sunscreen_interaction <- test$avg_daily_uv * test$sunscreen_freq
      interaction_count <- interaction_count + 1
      cat("  Created: uv_sunscreen_interaction\n")
    }

    # 2. Age * Sunburns last year
    # Older individuals with recent sunburns may have higher risk
    if("age" %in% names(train) && "sunburns_last_year" %in% names(train)) {
      train$age_sunburns_interaction <- train$age * train$sunburns_last_year
      test$age_sunburns_interaction <- test$age * test$sunburns_last_year
      interaction_count <- interaction_count + 1
      cat("  Created: age_sunburns_interaction\n")
    }

    # 3. Lesion size * Number of lesions
    # Larger lesions combined with multiple lesions indicates higher risk
    if("lesion_size_mm" %in% names(train) && "number_of_lesions" %in% names(train)) {
      train$lesion_size_count_interaction <- train$lesion_size_mm * train$number_of_lesions
      test$lesion_size_count_interaction <- test$lesion_size_mm * test$number_of_lesions
      interaction_count <- interaction_count + 1
      cat("  Created: lesion_size_count_interaction\n")
    }

    # 4. Age * Cumulative UV exposure (age * avg_daily_uv)
    # Represents lifetime cumulative UV exposure
    if("age" %in% names(train) && "avg_daily_uv" %in% names(train)) {
      train$cumulative_uv_interaction <- train$age * train$avg_daily_uv
      test$cumulative_uv_interaction <- test$age * test$avg_daily_uv
      interaction_count <- interaction_count + 1
      cat("  Created: cumulative_uv_interaction\n")
    }

    # 5. UV exposure * Protection score (sunscreen + hat + clothing)
    # How overall protection moderates UV risk
    if("avg_daily_uv" %in% names(train) && "sunscreen_freq" %in% names(train) &&
       "hat_use" %in% names(train) && "clothing_protection" %in% names(train)) {
      # Create protection score first
      train$protection_score <- (train$sunscreen_freq + train$hat_use + train$clothing_protection) / 3
      test$protection_score <- (test$sunscreen_freq + test$hat_use + test$clothing_protection) / 3
      
      # Then create interaction
      train$uv_protection_interaction <- train$avg_daily_uv * train$protection_score
      test$uv_protection_interaction <- test$avg_daily_uv * test$protection_score
      interaction_count <- interaction_count + 1
      cat("  Created: uv_protection_interaction\n")
    }

    # 6. Years lived at address * UV exposure
    # Longer residence in high UV area may increase cumulative exposure risk
    if("years_lived_at_address" %in% names(train) && "avg_daily_uv" %in% names(train)) {
      train$years_uv_interaction <- train$years_lived_at_address * train$avg_daily_uv
      test$years_uv_interaction <- test$years_lived_at_address * test$avg_daily_uv
      interaction_count <- interaction_count + 1
      cat("  Created: years_uv_interaction\n")
    }

    cat("  Created", interaction_count, "interaction terms\n\n")
  }

  # ============================================================================
  # Step 8: Feature Scaling/Normalization
  # ============================================================================
  if (scale_features) {
    cat("Step 8: Scaling numeric features...\n")

    # Identify numeric columns (excluding target, ID, and dummy variables)
    numeric_cols <- sapply(train, is.numeric)
    numeric_col_names <- names(train)[numeric_cols & !names(train) %in% c("Cancer", "X")]
    
    # Exclude dummy variables from scaling (they should remain 0/1)
    if(exists("dummy_var_names") && length(dummy_var_names) > 0) {
      numeric_col_names <- setdiff(numeric_col_names, dummy_var_names)
      cat("  Excluding", length(dummy_var_names), "dummy variables from scaling\n")
    }

    # Only scale columns that exist in both train and test to avoid indexing errors
    numeric_col_names <- intersect(numeric_col_names, names(test))

    # Store scaling parameters from training set
    scaling_params <- list()

    for(col in numeric_col_names) {
      # Compute scaling parameters from training data only
      col_mean <- mean(train[[col]], na.rm = TRUE)
      col_sd <- sd(train[[col]], na.rm = TRUE)

      # Avoid division by zero
      if(col_sd == 0 || is.na(col_sd)) col_sd <- 1

      scaling_params[[col]] <- list(mean = col_mean, sd = col_sd)

      # Scale train and test using training parameters
      train[[col]] <- (train[[col]] - col_mean) / col_sd
      test[[col]] <- (test[[col]] - col_mean) / col_sd
    }

    cat("  Scaled", length(numeric_col_names), "numeric features (excluding dummy variables)\n\n")
  }

  # ============================================================================
  # Final Summary
  # ============================================================================
  cat("=======================================================================\n")
  cat("Data Cleaning Completed Successfully\n")
  cat("=======================================================================\n")
  cat("Final training dimensions:", dim(train), "\n")
  cat("Final test dimensions:", dim(test), "\n")
  cat("Total features:", ncol(train) - 1 - ("X" %in% names(train)), "\n")
  cat("=======================================================================\n\n")

  return(list(train = train, test = test))
}
