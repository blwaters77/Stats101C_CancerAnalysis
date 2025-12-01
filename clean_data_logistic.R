# ==============================================================================
# Advanced Data Cleaning Script for Logistic Regression - Skin Cancer Dataset
# ==============================================================================
# This script performs comprehensive data preprocessing optimized for logistic
# regression including:
# - Variable removal and selection
# - Advanced missing value imputation (MICE)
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

clean_skin_cancer_logistic <- function(train, test, imputation_method = "mice",
                                        add_polynomials = TRUE,
                                        add_interactions = TRUE,
                                        add_splines = TRUE,
                                        scale_features = TRUE) {

  # Load required libraries
  if (!requireNamespace("mice", quietly = TRUE)) {
    stop("Package 'mice' is required but not installed. Install with: install.packages('mice')")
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

  cat("  Removed", length(vars_to_remove), "variables\n")
  cat("  Training dimensions:", dim(train), "\n")
  cat("  Test dimensions:", dim(test), "\n\n")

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
  # Step 3: Advanced Missing Value Imputation
  # ============================================================================
  cat("Step 3: Imputing missing values...\n")

  if (imputation_method == "mice") {
    cat("  Using MICE (Multivariate Imputation by Chained Equations)\n")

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

    if (train_missing_count > 0 || test_missing_count > 0) {
      # Combine for consistent imputation
      train_for_impute$.dataset <- "train"
      test_for_impute$.dataset <- "test"
      combined_data <- rbind(train_for_impute, test_for_impute)

      # Perform MICE imputation
      cat("  Running MICE imputation (this may take a few minutes)...\n")
      imputed_data <- mice::mice(combined_data[, names(combined_data) != ".dataset"],
                                  m = 1, maxit = 5, seed = 123, printFlag = FALSE)
      combined_imputed <- mice::complete(imputed_data, 1)

      # Split back
      train_indices <- which(combined_data$.dataset == "train")
      test_indices <- which(combined_data$.dataset == "test")

      train_imputed <- combined_imputed[train_indices, ]
      test_imputed <- combined_imputed[test_indices, ]

      # Add back target and ID
      if (!is.null(train_id)) train_imputed$X <- train_id
      if (!is.null(test_id)) test_imputed$X <- test_id
      train_imputed$Cancer <- train_target

      train <- train_imputed
      test <- test_imputed

      cat("  MICE imputation completed\n")
    } else {
      cat("  No missing values found, skipping imputation\n")
    }

  } else {
    # Fallback to simple imputation
    cat("  Using simple imputation (median for numeric, mode for categorical)\n")

    # Numeric imputation
    for(var in numeric_var_names) {
      if(sum(is.na(train[[var]])) > 0 || sum(is.na(test[[var]])) > 0) {
        median_value <- median(train[[var]], na.rm = TRUE)
        train[[var]][is.na(train[[var]])] <- median_value
        test[[var]][is.na(test[[var]])] <- median_value
      }
    }

    # Categorical imputation (mode)
    get_mode <- function(x) {
      x <- x[!is.na(x)]
      if(length(x) == 0) return(NA)
      ux <- unique(x)
      ux[which.max(tabulate(match(x, ux)))]
    }

    for(var in cat_var_names) {
      if(sum(is.na(train[[var]])) > 0 || sum(is.na(test[[var]])) > 0) {
        mode_value <- get_mode(train[[var]])
        train[[var]][is.na(train[[var]])] <- mode_value
        test[[var]][is.na(test[[var]])] <- mode_value
      }
    }
  }

  cat("  Missing value imputation completed\n\n")

  # ============================================================================
  # Step 4: Encode Categorical Variables
  # ============================================================================
  cat("Step 4: Encoding categorical variables...\n")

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

  # Separate ordinal from nominal
  ordinal_vars <- c()
  nominal_vars <- c()

  for(var in cat_var_names) {
    if(has_frequency_levels(train[[var]])) {
      ordinal_vars <- c(ordinal_vars, var)
    } else {
      nominal_vars <- c(nominal_vars, var)
    }
  }

  # Encode ordinal frequency variables
  for(var in ordinal_vars) {
    train[[var]] <- as.numeric(frequency_levels[as.character(train[[var]])])
    test[[var]] <- as.numeric(frequency_levels[as.character(test[[var]])])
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

        for(i in 1:ncol(spline_basis_train)) {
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

    # UV and Protection interactions
    if("avg_daily_uv" %in% names(train) && "sunscreen_freq" %in% names(train)) {
      train$uv_sunscreen <- train$avg_daily_uv * train$sunscreen_freq
      test$uv_sunscreen <- test$avg_daily_uv * test$sunscreen_freq
      interaction_count <- interaction_count + 1
    }

    if("avg_daily_uv" %in% names(train) && "hat_use" %in% names(train)) {
      train$uv_hat <- train$avg_daily_uv * train$hat_use
      test$uv_hat <- test$avg_daily_uv * test$hat_use
      interaction_count <- interaction_count + 1
    }

    if("avg_daily_uv" %in% names(train) && "clothing_protection" %in% names(train)) {
      train$uv_clothing <- train$avg_daily_uv * train$clothing_protection
      test$uv_clothing <- test$avg_daily_uv * test$clothing_protection
      interaction_count <- interaction_count + 1
    }

    if("avg_daily_uv" %in% names(train) && "sunscreen_spf" %in% names(train)) {
      train$uv_spf <- train$avg_daily_uv * train$sunscreen_spf
      test$uv_spf <- test$avg_daily_uv * test$sunscreen_spf
      interaction_count <- interaction_count + 1
    }

    # Age-related interactions
    if("age" %in% names(train) && "sunburns_last_year" %in% names(train)) {
      train$age_sunburns <- train$age * train$sunburns_last_year
      test$age_sunburns <- test$age * test$sunburns_last_year
      interaction_count <- interaction_count + 1
    }

    if("age" %in% names(train) && "BMI" %in% names(train)) {
      train$age_bmi <- train$age * train$BMI
      test$age_bmi <- test$age * test$BMI
      interaction_count <- interaction_count + 1
    }

    if("age" %in% names(train) && "family_history" %in% names(train)) {
      train$age_family_history <- train$age * train$family_history
      test$age_family_history <- test$age * test$family_history
      interaction_count <- interaction_count + 1
    }

    # Lesion characteristics interactions
    if("lesion_size_mm" %in% names(train) && "number_of_lesions" %in% names(train)) {
      train$lesion_size_count <- train$lesion_size_mm * train$number_of_lesions
      test$lesion_size_count <- test$lesion_size_mm * test$number_of_lesions
      interaction_count <- interaction_count + 1
    }

    # Risk factor combinations
    if("smoking_status" %in% names(train) && "alcohol_drinks_per_week" %in% names(train)) {
      train$smoke_alcohol <- train$smoking_status * train$alcohol_drinks_per_week
      test$smoke_alcohol <- test$smoking_status * test$alcohol_drinks_per_week
      interaction_count <- interaction_count + 1
    }

    if("immunosuppressed" %in% names(train) && "age" %in% names(train)) {
      train$immunosuppressed_age <- train$immunosuppressed * train$age
      test$immunosuppressed_age <- test$immunosuppressed * test$age
      interaction_count <- interaction_count + 1
    }

    if("tanning_bed_use" %in% names(train) && "age" %in% names(train)) {
      train$tanning_age <- train$tanning_bed_use * train$age
      test$tanning_age <- test$tanning_bed_use * test$age
      interaction_count <- interaction_count + 1
    }

    # UV exposure ratio (protection score)
    if("sunscreen_freq" %in% names(train) && "hat_use" %in% names(train) &&
       "clothing_protection" %in% names(train)) {
      train$protection_score <- (train$sunscreen_freq + train$hat_use + train$clothing_protection) / 3
      test$protection_score <- (test$sunscreen_freq + test$hat_use + test$clothing_protection) / 3
      interaction_count <- interaction_count + 1

      # UV exposure with protection score
      if("avg_daily_uv" %in% names(train)) {
        train$uv_protection_ratio <- train$avg_daily_uv / (train$protection_score + 0.1)
        test$uv_protection_ratio <- test$avg_daily_uv / (test$protection_score + 0.1)
        interaction_count <- interaction_count + 1
      }
    }

    # Cumulative sun exposure estimate
    if("age" %in% names(train) && "avg_daily_uv" %in% names(train)) {
      train$cumulative_uv_estimate <- train$age * train$avg_daily_uv
      test$cumulative_uv_estimate <- test$age * test$avg_daily_uv
      interaction_count <- interaction_count + 1
    }

    # Lesion risk score
    if("lesion_size_mm" %in% names(train) && "number_of_lesions" %in% names(train)) {
      train$lesion_risk_score <- log(train$lesion_size_mm + 1) * sqrt(train$number_of_lesions + 1)
      test$lesion_risk_score <- log(test$lesion_size_mm + 1) * sqrt(test$number_of_lesions + 1)
      interaction_count <- interaction_count + 1
    }

    cat("  Created", interaction_count, "interaction terms\n\n")
  }

  # ============================================================================
  # Step 8: Feature Scaling/Normalization
  # ============================================================================
  if (scale_features) {
    cat("Step 8: Scaling numeric features...\n")

    # Identify numeric columns (excluding target and ID)
    numeric_cols <- sapply(train, is.numeric)
    numeric_col_names <- names(train)[numeric_cols & names(train) != "Cancer" & names(train) != "X"]

    # Store scaling parameters from training set
    scaling_params <- list()

    for(col in numeric_col_names) {
      col_mean <- mean(train[[col]], na.rm = TRUE)
      col_sd <- sd(train[[col]], na.rm = TRUE)

      # Avoid division by zero
      if(col_sd == 0 || is.na(col_sd)) col_sd <- 1

      scaling_params[[col]] <- list(mean = col_mean, sd = col_sd)

      # Scale train and test using training parameters
      train[[col]] <- (train[[col]] - col_mean) / col_sd
      test[[col]] <- (test[[col]] - col_mean) / col_sd
    }

    cat("  Scaled", length(numeric_col_names), "numeric features\n\n")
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
