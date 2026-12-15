window.PROJECT_DATA = {
  "metadata": {
    "project": "Electricity Consumption Prediction System",
    "case_study": "Case Study No. 189",
    "dataset": {
      "is_synthetic": true,
      "source_generator": "src/generate_dataset.py",
      "random_state": 42,
      "total_records": 1000,
      "train_records": 800,
      "test_records": 200,
      "missing_values_imputed": 15,
      "missing_values_by_column": {
        "household_size": 0,
        "previous_usage_kwh": 7,
        "temperature_c": 8,
        "appliance_count": 0,
        "season": 0,
        "electricity_consumption_kwh": 0
      },
      "target_missing_values": 0,
      "target_mean_kwh": 440.97,
      "target_median_kwh": 418.3,
      "target_std_kwh": 156.49,
      "target_min_kwh": 103.2,
      "target_max_kwh": 998.9,
      "feature_summary": {
        "household_size": {
          "mean": 3.96,
          "median": 4.0,
          "std": 1.67,
          "min": 1.0,
          "max": 8.0
        },
        "previous_usage_kwh": {
          "mean": 392.15,
          "median": 384.2,
          "std": 125.78,
          "min": 92.5,
          "max": 827.9
        },
        "temperature_c": {
          "mean": 27.33,
          "median": 27.65,
          "std": 7.22,
          "min": 10.3,
          "max": 44.0
        },
        "appliance_count": {
          "mean": 8.28,
          "median": 8.0,
          "std": 3.19,
          "min": 2.0,
          "max": 18.0
        }
      },
      "season_distribution": {
        "Summer": 308,
        "Winter": 258,
        "Monsoon": 237,
        "Spring": 197
      },
      "disclaimer": "This dataset is synthetically generated using physical and seasonal rules for educational ML evaluation. Model scores reflect performance on this synthetic distribution and do not establish real-world utility forecasting accuracy."
    },
    "experiment_config": {
      "test_size": 0.2,
      "random_state": 42,
      "outer_cv_folds": 5,
      "inner_cv_folds": 5,
      "selection_criterion": "Lowest mean Outer 5-Fold CV RMSE (test set excluded from selection and tuning)",
      "scoring_metrics": [
        "MAE",
        "RMSE",
        "R2"
      ]
    },
    "library_versions": {
      "python": "3.14.8",
      "scikit_learn": "1.9.1",
      "pandas": "3.1.2",
      "numpy": "2.5.5",
      "joblib": "1.6.0",
      "matplotlib": "3.11.2",
      "streamlit": "1.68.0"
    },
    "best_model": "Polynomial Regression (Degree 2, Ridge)",
    "best_model_hyperparameters": {
      "alpha": 0.1
    },
    "model_artifact": {
      "path": "models/electricity_consumption_pipeline.joblib",
      "compression": "compress=3",
      "size_mb": 0.002
    },
    "model_comparison": [
      {
        "Model": "Linear Regression",
        "CV_MAE": 28.2,
        "CV_MAE_STD": 1.35,
        "CV_RMSE": 37.36,
        "CV_RMSE_STD": 1.95,
        "CV_R2": 0.9397,
        "CV_R2_STD": 0.004,
        "Test_MAE": 29.02,
        "Test_RMSE": 40.09,
        "Test_R2": 0.9445,
        "Hyperparameters": {},
        "Best_Params": {}
      },
      {
        "Model": "Polynomial Regression (Degree 2, Ridge)",
        "CV_MAE": 17.09,
        "CV_MAE_STD": 1.47,
        "CV_RMSE": 22.79,
        "CV_RMSE_STD": 2.08,
        "CV_R2": 0.9776,
        "CV_R2_STD": 0.0027,
        "Test_MAE": 16.88,
        "Test_RMSE": 21.57,
        "Test_R2": 0.9839,
        "Hyperparameters": {
          "alpha": 0.1
        },
        "Best_Params": {
          "model__alpha": 0.1
        }
      },
      {
        "Model": "Decision Tree Regressor",
        "CV_MAE": 30.53,
        "CV_MAE_STD": 1.99,
        "CV_RMSE": 39.67,
        "CV_RMSE_STD": 3.96,
        "CV_R2": 0.9322,
        "CV_R2_STD": 0.0075,
        "Test_MAE": 27.13,
        "Test_RMSE": 34.78,
        "Test_R2": 0.9582,
        "Hyperparameters": {
          "max_depth": 10,
          "min_samples_leaf": 2,
          "min_samples_split": 5
        },
        "Best_Params": {
          "model__max_depth": 10,
          "model__min_samples_leaf": 2,
          "model__min_samples_split": 5
        }
      },
      {
        "Model": "Random Forest Regressor",
        "CV_MAE": 21.62,
        "CV_MAE_STD": 1.63,
        "CV_RMSE": 28.93,
        "CV_RMSE_STD": 3.65,
        "CV_R2": 0.9638,
        "CV_R2_STD": 0.0067,
        "Test_MAE": 22.7,
        "Test_RMSE": 28.84,
        "Test_R2": 0.9713,
        "Hyperparameters": {
          "max_depth": null,
          "min_samples_leaf": 1,
          "n_estimators": 250
        },
        "Best_Params": {
          "model__max_depth": null,
          "model__min_samples_leaf": 1,
          "model__n_estimators": 250
        }
      }
    ],
    "feature_importance": [
      {
        "Feature": "temperature_c",
        "Feature_Label": "Ambient Temperature (\u00b0C)",
        "RMSE_Increase_kWh": 81.63,
        "Importance_Pct": 33.13
      },
      {
        "Feature": "previous_usage_kwh",
        "Feature_Label": "Previous Usage (kWh)",
        "RMSE_Increase_kWh": 58.84,
        "Importance_Pct": 23.88
      },
      {
        "Feature": "appliance_count",
        "Feature_Label": "Appliance Count",
        "RMSE_Increase_kWh": 57.29,
        "Importance_Pct": 23.25
      },
      {
        "Feature": "household_size",
        "Feature_Label": "Household Size",
        "RMSE_Increase_kWh": 33.32,
        "Importance_Pct": 13.52
      },
      {
        "Feature": "season",
        "Feature_Label": "Season",
        "RMSE_Increase_kWh": 15.3,
        "Importance_Pct": 6.21
      }
    ]
  },
  "model_math": {
    "num_cols": [
      "household_size",
      "previous_usage_kwh",
      "temperature_c",
      "appliance_count"
    ],
    "medians": [
      4.0,
      383.7,
      27.7,
      8.0
    ],
    "poly_powers": [
      [
        1,
        0,
        0,
        0
      ],
      [
        0,
        1,
        0,
        0
      ],
      [
        0,
        0,
        1,
        0
      ],
      [
        0,
        0,
        0,
        1
      ],
      [
        2,
        0,
        0,
        0
      ],
      [
        1,
        1,
        0,
        0
      ],
      [
        1,
        0,
        1,
        0
      ],
      [
        1,
        0,
        0,
        1
      ],
      [
        0,
        2,
        0,
        0
      ],
      [
        0,
        1,
        1,
        0
      ],
      [
        0,
        1,
        0,
        1
      ],
      [
        0,
        0,
        2,
        0
      ],
      [
        0,
        0,
        1,
        1
      ],
      [
        0,
        0,
        0,
        2
      ]
    ],
    "poly_names": [
      "household_size",
      "previous_usage_kwh",
      "temperature_c",
      "appliance_count",
      "household_size^2",
      "household_size previous_usage_kwh",
      "household_size temperature_c",
      "household_size appliance_count",
      "previous_usage_kwh^2",
      "previous_usage_kwh temperature_c",
      "previous_usage_kwh appliance_count",
      "temperature_c^2",
      "temperature_c appliance_count",
      "appliance_count^2"
    ],
    "scaler_mean": [
      3.96,
      391.91237500000034,
      27.316250000000004,
      8.275,
      18.4225,
      1732.7585000000024,
      107.56474999999986,
      36.71375,
      168858.94016250013,
      10762.9455875,
      3590.6007499999996,
      798.9017250000003,
      224.3921249999999,
      78.44
    ],
    "scaler_scale": [
      1.655566368346493,
      123.5460662439698,
      7.261143913840295,
      3.1566398274114262,
      14.683800385118294,
      1206.0497157985442,
      53.92905276784952,
      26.85603863077167,
      104014.01252352004,
      4667.463410946773,
      2349.2697211526065,
      393.6157500726749,
      102.95730486703877,
      56.01228793755886
    ],
    "ohe_categories": [
      "Monsoon",
      "Spring",
      "Summer",
      "Winter"
    ],
    "feature_names": [
      "household_size",
      "previous_usage_kwh",
      "temperature_c",
      "appliance_count",
      "household_size^2",
      "household_size previous_usage_kwh",
      "household_size temperature_c",
      "household_size appliance_count",
      "previous_usage_kwh^2",
      "previous_usage_kwh temperature_c",
      "previous_usage_kwh appliance_count",
      "temperature_c^2",
      "temperature_c appliance_count",
      "appliance_count^2",
      "season_Monsoon",
      "season_Spring",
      "season_Summer",
      "season_Winter"
    ],
    "coefs": [
      42.97190068404469,
      33.58110065050294,
      -229.0600697301642,
      37.13639881765403,
      8.903096772719485,
      -53.507697594877186,
      -9.214636130156096,
      41.111484278987916,
      44.88650151427897,
      21.280953174617913,
      -47.70585835466466,
      266.69677135690654,
      17.491270300235257,
      6.786792833589583,
      -12.258737486917404,
      -25.337077920667827,
      28.265201858379296,
      9.33061354659269
    ],
    "intercept": 438.35062608802843,
    "verify_summer_pred": 644.94
  },
  "sample_points": [
    {
      "household_size": 4,
      "previous_usage_kwh": 446.4,
      "temperature_c": 29.4,
      "appliance_count": 10,
      "season": "Spring",
      "electricity_consumption_kwh": 437.4
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 421.8,
      "temperature_c": 31.8,
      "appliance_count": 10,
      "season": "Summer",
      "electricity_consumption_kwh": 477.5
    },
    {
      "household_size": 5,
      "previous_usage_kwh": 520.1,
      "temperature_c": 27.1,
      "appliance_count": 11,
      "season": "Monsoon",
      "electricity_consumption_kwh": 535.3
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 283.1,
      "temperature_c": 27.6,
      "appliance_count": 3,
      "season": "Spring",
      "electricity_consumption_kwh": 208.3
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 411.7,
      "temperature_c": 35.9,
      "appliance_count": 7,
      "season": "Summer",
      "electricity_consumption_kwh": 512.7
    },
    {
      "household_size": 2,
      "previous_usage_kwh": 242.6,
      "temperature_c": 18.2,
      "appliance_count": 7,
      "season": "Winter",
      "electricity_consumption_kwh": 283.1
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 361.3,
      "temperature_c": 31.5,
      "appliance_count": 5,
      "season": "Monsoon",
      "electricity_consumption_kwh": 371.9
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 387.7,
      "temperature_c": 33.5,
      "appliance_count": 8,
      "season": "Monsoon",
      "electricity_consumption_kwh": 492.9
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 382.4,
      "temperature_c": 31.1,
      "appliance_count": 8,
      "season": "Summer",
      "electricity_consumption_kwh": 434.8
    },
    {
      "household_size": 2,
      "previous_usage_kwh": 242.9,
      "temperature_c": 26.4,
      "appliance_count": 5,
      "season": "Monsoon",
      "electricity_consumption_kwh": 245.0
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 442.3,
      "temperature_c": 17.3,
      "appliance_count": 13,
      "season": "Winter",
      "electricity_consumption_kwh": 491.2
    },
    {
      "household_size": 6,
      "previous_usage_kwh": 524.8,
      "temperature_c": 21.5,
      "appliance_count": 10,
      "season": "Winter",
      "electricity_consumption_kwh": 528.8
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 377.4,
      "temperature_c": 29.8,
      "appliance_count": 8,
      "season": "Monsoon",
      "electricity_consumption_kwh": 407.8
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 369.3,
      "temperature_c": 29.4,
      "appliance_count": 8,
      "season": "Monsoon",
      "electricity_consumption_kwh": 399.2
    },
    {
      "household_size": 2,
      "previous_usage_kwh": 248.2,
      "temperature_c": 33.4,
      "appliance_count": 4,
      "season": "Summer",
      "electricity_consumption_kwh": 381.6
    },
    {
      "household_size": 5,
      "previous_usage_kwh": 535.8,
      "temperature_c": 26.8,
      "appliance_count": 12,
      "season": "Spring",
      "electricity_consumption_kwh": 493.5
    },
    {
      "household_size": 2,
      "previous_usage_kwh": 197.9,
      "temperature_c": 13.2,
      "appliance_count": 5,
      "season": "Winter",
      "electricity_consumption_kwh": 263.6
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 320.4,
      "temperature_c": 30.7,
      "appliance_count": 4,
      "season": "Monsoon",
      "electricity_consumption_kwh": 303.3
    },
    {
      "household_size": 2,
      "previous_usage_kwh": 196.3,
      "temperature_c": 18.2,
      "appliance_count": 4,
      "season": "Winter",
      "electricity_consumption_kwh": 186.1
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 292.8,
      "temperature_c": 16.1,
      "appliance_count": 5,
      "season": "Winter",
      "electricity_consumption_kwh": 300.5
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 362.7,
      "temperature_c": 26.4,
      "appliance_count": 7,
      "season": "Monsoon",
      "electricity_consumption_kwh": 368.2
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 364.5,
      "temperature_c": 37.5,
      "appliance_count": 8,
      "season": "Summer",
      "electricity_consumption_kwh": 527.8
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 398.5,
      "temperature_c": 16.0,
      "appliance_count": 8,
      "season": "Winter",
      "electricity_consumption_kwh": 398.3
    },
    {
      "household_size": 2,
      "previous_usage_kwh": 279.9,
      "temperature_c": 28.7,
      "appliance_count": 6,
      "season": "Monsoon",
      "electricity_consumption_kwh": 265.2
    },
    {
      "household_size": 2,
      "previous_usage_kwh": 289.5,
      "temperature_c": 28.6,
      "appliance_count": 8,
      "season": "Monsoon",
      "electricity_consumption_kwh": 319.4
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 325.5,
      "temperature_c": 31.0,
      "appliance_count": 8,
      "season": "Monsoon",
      "electricity_consumption_kwh": 368.5
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 415.8,
      "temperature_c": 37.4,
      "appliance_count": 7,
      "season": "Summer",
      "electricity_consumption_kwh": 574.9
    },
    {
      "household_size": 1,
      "previous_usage_kwh": 227.4,
      "temperature_c": 35.0,
      "appliance_count": 4,
      "season": "Summer",
      "electricity_consumption_kwh": 337.8
    },
    {
      "household_size": 6,
      "previous_usage_kwh": 471.3,
      "temperature_c": 20.0,
      "appliance_count": 8,
      "season": "Spring",
      "electricity_consumption_kwh": 436.2
    },
    {
      "household_size": 5,
      "previous_usage_kwh": 492.6,
      "temperature_c": 25.5,
      "appliance_count": 12,
      "season": "Monsoon",
      "electricity_consumption_kwh": 500.2
    },
    {
      "household_size": 5,
      "previous_usage_kwh": 452.8,
      "temperature_c": 25.2,
      "appliance_count": 10,
      "season": "Monsoon",
      "electricity_consumption_kwh": 437.6
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 348.2,
      "temperature_c": 15.0,
      "appliance_count": 8,
      "season": "Winter",
      "electricity_consumption_kwh": 374.8
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 226.2,
      "temperature_c": 24.6,
      "appliance_count": 6,
      "season": "Spring",
      "electricity_consumption_kwh": 260.2
    },
    {
      "household_size": 6,
      "previous_usage_kwh": 518.9,
      "temperature_c": 18.0,
      "appliance_count": 8,
      "season": "Winter",
      "electricity_consumption_kwh": 469.3
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 297.8,
      "temperature_c": 14.6,
      "appliance_count": 7,
      "season": "Winter",
      "electricity_consumption_kwh": 327.1
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 292.1,
      "temperature_c": 21.6,
      "appliance_count": 7,
      "season": "Winter",
      "electricity_consumption_kwh": 297.0
    },
    {
      "household_size": 2,
      "previous_usage_kwh": 276.3,
      "temperature_c": 18.7,
      "appliance_count": 7,
      "season": "Winter",
      "electricity_consumption_kwh": 308.4
    },
    {
      "household_size": 7,
      "previous_usage_kwh": 560.9,
      "temperature_c": 14.7,
      "appliance_count": 13,
      "season": "Winter",
      "electricity_consumption_kwh": 618.5
    },
    {
      "household_size": 7,
      "previous_usage_kwh": 570.7,
      "temperature_c": 27.1,
      "appliance_count": 11,
      "season": "Spring",
      "electricity_consumption_kwh": 544.6
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 415.2,
      "temperature_c": 32.3,
      "appliance_count": 8,
      "season": "Summer",
      "electricity_consumption_kwh": 462.2
    },
    {
      "household_size": 2,
      "previous_usage_kwh": 396.0,
      "temperature_c": 11.5,
      "appliance_count": 10,
      "season": "Winter",
      "electricity_consumption_kwh": 444.6
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 413.1,
      "temperature_c": 37.5,
      "appliance_count": 9,
      "season": "Summer",
      "electricity_consumption_kwh": 611.8
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 372.3,
      "temperature_c": 30.3,
      "appliance_count": 7,
      "season": "Monsoon",
      "electricity_consumption_kwh": 420.1
    },
    {
      "household_size": 7,
      "previous_usage_kwh": 674.0,
      "temperature_c": 29.0,
      "appliance_count": 14,
      "season": "Monsoon",
      "electricity_consumption_kwh": 699.5
    },
    {
      "household_size": 6,
      "previous_usage_kwh": 542.9,
      "temperature_c": 25.8,
      "appliance_count": 10,
      "season": "Monsoon",
      "electricity_consumption_kwh": 541.9
    },
    {
      "household_size": 2,
      "previous_usage_kwh": 319.1,
      "temperature_c": 30.2,
      "appliance_count": 7,
      "season": "Monsoon",
      "electricity_consumption_kwh": 358.5
    },
    {
      "household_size": 6,
      "previous_usage_kwh": 519.0,
      "temperature_c": 31.8,
      "appliance_count": 9,
      "season": "Summer",
      "electricity_consumption_kwh": 493.7
    },
    {
      "household_size": 5,
      "previous_usage_kwh": 453.1,
      "temperature_c": 18.1,
      "appliance_count": 7,
      "season": "Winter",
      "electricity_consumption_kwh": 409.6
    },
    {
      "household_size": 5,
      "previous_usage_kwh": 367.1,
      "temperature_c": 26.1,
      "appliance_count": 7,
      "season": "Monsoon",
      "electricity_consumption_kwh": 369.5
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 313.0,
      "temperature_c": 27.2,
      "appliance_count": 6,
      "season": "Monsoon",
      "electricity_consumption_kwh": 280.9
    },
    {
      "household_size": 2,
      "previous_usage_kwh": 366.7,
      "temperature_c": 30.4,
      "appliance_count": 9,
      "season": "Monsoon",
      "electricity_consumption_kwh": 393.8
    },
    {
      "household_size": 2,
      "previous_usage_kwh": 201.5,
      "temperature_c": 20.1,
      "appliance_count": 5,
      "season": "Winter",
      "electricity_consumption_kwh": 215.5
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 325.5,
      "temperature_c": 18.9,
      "appliance_count": 8,
      "season": "Winter",
      "electricity_consumption_kwh": 334.4
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 309.2,
      "temperature_c": 16.8,
      "appliance_count": 6,
      "season": "Winter",
      "electricity_consumption_kwh": 359.1
    },
    {
      "household_size": 5,
      "previous_usage_kwh": 452.1,
      "temperature_c": 19.9,
      "appliance_count": 9,
      "season": "Winter",
      "electricity_consumption_kwh": 449.8
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 247.8,
      "temperature_c": 26.1,
      "appliance_count": 5,
      "season": "Spring",
      "electricity_consumption_kwh": 240.1
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 476.3,
      "temperature_c": 35.5,
      "appliance_count": 9,
      "season": "Summer",
      "electricity_consumption_kwh": 606.5
    },
    {
      "household_size": 2,
      "previous_usage_kwh": 330.0,
      "temperature_c": 39.7,
      "appliance_count": 7,
      "season": "Summer",
      "electricity_consumption_kwh": 560.1
    },
    {
      "household_size": 5,
      "previous_usage_kwh": 469.1,
      "temperature_c": 24.1,
      "appliance_count": 11,
      "season": "Spring",
      "electricity_consumption_kwh": 481.8
    },
    {
      "household_size": 1,
      "previous_usage_kwh": 111.9,
      "temperature_c": 16.8,
      "appliance_count": 3,
      "season": "Winter",
      "electricity_consumption_kwh": 153.4
    },
    {
      "household_size": 6,
      "previous_usage_kwh": 520.9,
      "temperature_c": 20.8,
      "appliance_count": 12,
      "season": "Winter",
      "electricity_consumption_kwh": 513.2
    },
    {
      "household_size": 6,
      "previous_usage_kwh": 499.0,
      "temperature_c": 23.4,
      "appliance_count": 12,
      "season": "Spring",
      "electricity_consumption_kwh": 509.5
    },
    {
      "household_size": 5,
      "previous_usage_kwh": 435.4,
      "temperature_c": 18.4,
      "appliance_count": 9,
      "season": "Winter",
      "electricity_consumption_kwh": 451.8
    },
    {
      "household_size": 2,
      "previous_usage_kwh": 206.4,
      "temperature_c": 25.2,
      "appliance_count": 3,
      "season": "Spring",
      "electricity_consumption_kwh": 180.9
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 345.5,
      "temperature_c": 26.7,
      "appliance_count": 9,
      "season": "Monsoon",
      "electricity_consumption_kwh": 364.7
    },
    {
      "household_size": 2,
      "previous_usage_kwh": 239.2,
      "temperature_c": 36.3,
      "appliance_count": 3,
      "season": "Summer",
      "electricity_consumption_kwh": 378.8
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 481.3,
      "temperature_c": 38.7,
      "appliance_count": 11,
      "season": "Summer",
      "electricity_consumption_kwh": 722.7
    },
    {
      "household_size": 5,
      "previous_usage_kwh": 559.0,
      "temperature_c": 34.5,
      "appliance_count": 13,
      "season": "Summer",
      "electricity_consumption_kwh": 714.3
    },
    {
      "household_size": 6,
      "previous_usage_kwh": 448.4,
      "temperature_c": 21.4,
      "appliance_count": 8,
      "season": "Winter",
      "electricity_consumption_kwh": 458.5
    },
    {
      "household_size": 5,
      "previous_usage_kwh": 451.7,
      "temperature_c": 36.5,
      "appliance_count": 9,
      "season": "Summer",
      "electricity_consumption_kwh": 641.3
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 431.4,
      "temperature_c": 17.6,
      "appliance_count": 10,
      "season": "Winter",
      "electricity_consumption_kwh": 463.9
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 273.5,
      "temperature_c": 24.0,
      "appliance_count": 6,
      "season": "Spring",
      "electricity_consumption_kwh": 249.1
    },
    {
      "household_size": 6,
      "previous_usage_kwh": 576.4,
      "temperature_c": 32.4,
      "appliance_count": 12,
      "season": "Monsoon",
      "electricity_consumption_kwh": 630.0
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 287.1,
      "temperature_c": 22.4,
      "appliance_count": 8,
      "season": "Spring",
      "electricity_consumption_kwh": 318.5
    },
    {
      "household_size": 7,
      "previous_usage_kwh": 555.3,
      "temperature_c": 31.2,
      "appliance_count": 9,
      "season": "Monsoon",
      "electricity_consumption_kwh": 574.1
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 381.1,
      "temperature_c": 16.3,
      "appliance_count": 9,
      "season": "Winter",
      "electricity_consumption_kwh": 417.3
    },
    {
      "household_size": 2,
      "previous_usage_kwh": 261.9,
      "temperature_c": 33.7,
      "appliance_count": 5,
      "season": "Summer",
      "electricity_consumption_kwh": 367.0
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 371.6,
      "temperature_c": 26.9,
      "appliance_count": 9,
      "season": "Monsoon",
      "electricity_consumption_kwh": 377.7
    },
    {
      "household_size": 1,
      "previous_usage_kwh": 230.8,
      "temperature_c": 39.6,
      "appliance_count": 5,
      "season": "Summer",
      "electricity_consumption_kwh": 440.3
    },
    {
      "household_size": 7,
      "previous_usage_kwh": 641.4,
      "temperature_c": 39.3,
      "appliance_count": 11,
      "season": "Summer",
      "electricity_consumption_kwh": 853.9
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 319.7,
      "temperature_c": 27.2,
      "appliance_count": 8,
      "season": "Spring",
      "electricity_consumption_kwh": 295.9
    },
    {
      "household_size": 1,
      "previous_usage_kwh": 141.0,
      "temperature_c": 27.2,
      "appliance_count": 3,
      "season": "Spring",
      "electricity_consumption_kwh": 122.1
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 353.8,
      "temperature_c": 38.2,
      "appliance_count": 9,
      "season": "Summer",
      "electricity_consumption_kwh": 587.4
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 298.5,
      "temperature_c": 27.2,
      "appliance_count": 6,
      "season": "Monsoon",
      "electricity_consumption_kwh": 314.9
    },
    {
      "household_size": 1,
      "previous_usage_kwh": 219.1,
      "temperature_c": 38.0,
      "appliance_count": 5,
      "season": "Summer",
      "electricity_consumption_kwh": 380.4
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 385.2,
      "temperature_c": 15.3,
      "appliance_count": 9,
      "season": "Winter",
      "electricity_consumption_kwh": 413.0
    },
    {
      "household_size": 2,
      "previous_usage_kwh": 295.0,
      "temperature_c": 19.9,
      "appliance_count": 5,
      "season": "Winter",
      "electricity_consumption_kwh": 283.7
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 302.7,
      "temperature_c": 21.4,
      "appliance_count": 6,
      "season": "Spring",
      "electricity_consumption_kwh": 293.8
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 320.4,
      "temperature_c": 21.9,
      "appliance_count": 7,
      "season": "Winter",
      "electricity_consumption_kwh": 332.0
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 297.0,
      "temperature_c": 24.4,
      "appliance_count": 5,
      "season": "Spring",
      "electricity_consumption_kwh": 275.1
    },
    {
      "household_size": 6,
      "previous_usage_kwh": 483.7,
      "temperature_c": 37.5,
      "appliance_count": 8,
      "season": "Summer",
      "electricity_consumption_kwh": 693.4
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 375.0,
      "temperature_c": 24.2,
      "appliance_count": 8,
      "season": "Monsoon",
      "electricity_consumption_kwh": 364.1
    },
    {
      "household_size": 2,
      "previous_usage_kwh": 269.0,
      "temperature_c": 31.0,
      "appliance_count": 6,
      "season": "Monsoon",
      "electricity_consumption_kwh": 309.6
    },
    {
      "household_size": 1,
      "previous_usage_kwh": 160.5,
      "temperature_c": 18.2,
      "appliance_count": 2,
      "season": "Winter",
      "electricity_consumption_kwh": 140.2
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 450.7,
      "temperature_c": 37.3,
      "appliance_count": 8,
      "season": "Summer",
      "electricity_consumption_kwh": 602.8
    },
    {
      "household_size": 6,
      "previous_usage_kwh": 553.6,
      "temperature_c": 29.6,
      "appliance_count": 12,
      "season": "Monsoon",
      "electricity_consumption_kwh": 563.0
    },
    {
      "household_size": 1,
      "previous_usage_kwh": 171.8,
      "temperature_c": 33.3,
      "appliance_count": 3,
      "season": "Summer",
      "electricity_consumption_kwh": 238.4
    },
    {
      "household_size": 6,
      "previous_usage_kwh": 639.0,
      "temperature_c": 34.2,
      "appliance_count": 15,
      "season": "Summer",
      "electricity_consumption_kwh": 798.6
    },
    {
      "household_size": 6,
      "previous_usage_kwh": 486.4,
      "temperature_c": 30.4,
      "appliance_count": 10,
      "season": "Summer",
      "electricity_consumption_kwh": 532.2
    },
    {
      "household_size": 6,
      "previous_usage_kwh": 608.5,
      "temperature_c": 22.2,
      "appliance_count": 13,
      "season": "Winter",
      "electricity_consumption_kwh": 587.4
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 568.5,
      "temperature_c": 40.9,
      "appliance_count": 14,
      "season": "Summer",
      "electricity_consumption_kwh": 900.8
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 362.0,
      "temperature_c": 18.8,
      "appliance_count": 7,
      "season": "Winter",
      "electricity_consumption_kwh": 371.1
    },
    {
      "household_size": 6,
      "previous_usage_kwh": 549.6,
      "temperature_c": 29.1,
      "appliance_count": 12,
      "season": "Spring",
      "electricity_consumption_kwh": 514.2
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 358.3,
      "temperature_c": 30.5,
      "appliance_count": 8,
      "season": "Summer",
      "electricity_consumption_kwh": 443.2
    },
    {
      "household_size": 7,
      "previous_usage_kwh": 665.7,
      "temperature_c": 21.5,
      "appliance_count": 16,
      "season": "Spring",
      "electricity_consumption_kwh": 643.5
    },
    {
      "household_size": 8,
      "previous_usage_kwh": 619.9,
      "temperature_c": 24.9,
      "appliance_count": 11,
      "season": "Spring",
      "electricity_consumption_kwh": 579.7
    },
    {
      "household_size": 2,
      "previous_usage_kwh": 379.1,
      "temperature_c": 36.8,
      "appliance_count": 8,
      "season": "Summer",
      "electricity_consumption_kwh": 529.9
    },
    {
      "household_size": 2,
      "previous_usage_kwh": 211.4,
      "temperature_c": 33.7,
      "appliance_count": 2,
      "season": "Summer",
      "electricity_consumption_kwh": 319.2
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 372.7,
      "temperature_c": 14.2,
      "appliance_count": 8,
      "season": "Winter",
      "electricity_consumption_kwh": 431.2
    },
    {
      "household_size": 2,
      "previous_usage_kwh": 283.7,
      "temperature_c": 29.3,
      "appliance_count": 6,
      "season": "Monsoon",
      "electricity_consumption_kwh": 252.9
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 373.6,
      "temperature_c": 29.4,
      "appliance_count": 8,
      "season": "Monsoon",
      "electricity_consumption_kwh": 403.5
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 454.9,
      "temperature_c": 36.2,
      "appliance_count": 8,
      "season": "Summer",
      "electricity_consumption_kwh": 584.4
    },
    {
      "household_size": 6,
      "previous_usage_kwh": 532.4,
      "temperature_c": 20.4,
      "appliance_count": 11,
      "season": "Winter",
      "electricity_consumption_kwh": 536.1
    },
    {
      "household_size": 5,
      "previous_usage_kwh": 477.2,
      "temperature_c": 35.8,
      "appliance_count": 9,
      "season": "Summer",
      "electricity_consumption_kwh": 613.2
    },
    {
      "household_size": 8,
      "previous_usage_kwh": 583.6,
      "temperature_c": 35.8,
      "appliance_count": 12,
      "season": "Summer",
      "electricity_consumption_kwh": 763.7
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 455.7,
      "temperature_c": 31.5,
      "appliance_count": 10,
      "season": "Summer",
      "electricity_consumption_kwh": 506.9
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 224.6,
      "temperature_c": 15.7,
      "appliance_count": 5,
      "season": "Winter",
      "electricity_consumption_kwh": 250.3
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 293.2,
      "temperature_c": 28.2,
      "appliance_count": 6,
      "season": "Spring",
      "electricity_consumption_kwh": 265.2
    },
    {
      "household_size": 2,
      "previous_usage_kwh": 297.8,
      "temperature_c": 27.9,
      "appliance_count": 9,
      "season": "Monsoon",
      "electricity_consumption_kwh": 317.3
    },
    {
      "household_size": 5,
      "previous_usage_kwh": 486.7,
      "temperature_c": 32.9,
      "appliance_count": 11,
      "season": "Summer",
      "electricity_consumption_kwh": 611.7
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 406.5,
      "temperature_c": 29.2,
      "appliance_count": 9,
      "season": "Spring",
      "electricity_consumption_kwh": 394.2
    },
    {
      "household_size": 5,
      "previous_usage_kwh": 447.3,
      "temperature_c": 24.3,
      "appliance_count": 8,
      "season": "Spring",
      "electricity_consumption_kwh": 430.5
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 397.8,
      "temperature_c": 39.1,
      "appliance_count": 9,
      "season": "Summer",
      "electricity_consumption_kwh": 610.5
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 430.7,
      "temperature_c": 19.2,
      "appliance_count": 10,
      "season": "Winter",
      "electricity_consumption_kwh": 449.7
    },
    {
      "household_size": 5,
      "previous_usage_kwh": 386.0,
      "temperature_c": 28.5,
      "appliance_count": 6,
      "season": "Spring",
      "electricity_consumption_kwh": 374.7
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 250.7,
      "temperature_c": 25.4,
      "appliance_count": 5,
      "season": "Spring",
      "electricity_consumption_kwh": 222.0
    },
    {
      "household_size": 6,
      "previous_usage_kwh": 524.3,
      "temperature_c": 18.7,
      "appliance_count": 13,
      "season": "Winter",
      "electricity_consumption_kwh": 544.4
    },
    {
      "household_size": 2,
      "previous_usage_kwh": 149.9,
      "temperature_c": 24.9,
      "appliance_count": 2,
      "season": "Monsoon",
      "electricity_consumption_kwh": 132.8
    },
    {
      "household_size": 5,
      "previous_usage_kwh": 380.2,
      "temperature_c": 14.7,
      "appliance_count": 8,
      "season": "Winter",
      "electricity_consumption_kwh": 406.0
    },
    {
      "household_size": 5,
      "previous_usage_kwh": 340.7,
      "temperature_c": 26.6,
      "appliance_count": 9,
      "season": "Spring",
      "electricity_consumption_kwh": 379.6
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 412.7,
      "temperature_c": 25.8,
      "appliance_count": 11,
      "season": "Monsoon",
      "electricity_consumption_kwh": 432.9
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 321.4,
      "temperature_c": 27.6,
      "appliance_count": 6,
      "season": "Monsoon",
      "electricity_consumption_kwh": 332.1
    },
    {
      "household_size": 2,
      "previous_usage_kwh": 329.1,
      "temperature_c": 37.6,
      "appliance_count": 7,
      "season": "Summer",
      "electricity_consumption_kwh": 507.4
    },
    {
      "household_size": 6,
      "previous_usage_kwh": 559.7,
      "temperature_c": 36.9,
      "appliance_count": 11,
      "season": "Summer",
      "electricity_consumption_kwh": 749.6
    },
    {
      "household_size": 6,
      "previous_usage_kwh": 487.9,
      "temperature_c": 27.1,
      "appliance_count": 9,
      "season": "Spring",
      "electricity_consumption_kwh": 466.3
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 436.2,
      "temperature_c": 32.6,
      "appliance_count": 9,
      "season": "Summer",
      "electricity_consumption_kwh": 502.2
    },
    {
      "household_size": 5,
      "previous_usage_kwh": 504.3,
      "temperature_c": 28.4,
      "appliance_count": 10,
      "season": "Monsoon",
      "electricity_consumption_kwh": 503.4
    },
    {
      "household_size": 2,
      "previous_usage_kwh": 352.6,
      "temperature_c": 15.6,
      "appliance_count": 10,
      "season": "Winter",
      "electricity_consumption_kwh": 389.4
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 219.2,
      "temperature_c": 20.8,
      "appliance_count": 2,
      "season": "Winter",
      "electricity_consumption_kwh": 200.8
    },
    {
      "household_size": 6,
      "previous_usage_kwh": 511.9,
      "temperature_c": 26.8,
      "appliance_count": 12,
      "season": "Spring",
      "electricity_consumption_kwh": 487.0
    },
    {
      "household_size": 6,
      "previous_usage_kwh": 568.4,
      "temperature_c": 27.7,
      "appliance_count": 14,
      "season": "Monsoon",
      "electricity_consumption_kwh": 564.7
    },
    {
      "household_size": 1,
      "previous_usage_kwh": 155.4,
      "temperature_c": 20.5,
      "appliance_count": 3,
      "season": "Winter",
      "electricity_consumption_kwh": 173.9
    },
    {
      "household_size": 5,
      "previous_usage_kwh": 463.7,
      "temperature_c": 13.7,
      "appliance_count": 10,
      "season": "Winter",
      "electricity_consumption_kwh": 506.2
    },
    {
      "household_size": 5,
      "previous_usage_kwh": 467.1,
      "temperature_c": 16.5,
      "appliance_count": 12,
      "season": "Winter",
      "electricity_consumption_kwh": 504.3
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 385.2,
      "temperature_c": 35.5,
      "appliance_count": 5,
      "season": "Summer",
      "electricity_consumption_kwh": 472.0
    },
    {
      "household_size": 6,
      "previous_usage_kwh": 515.2,
      "temperature_c": 28.9,
      "appliance_count": 12,
      "season": "Spring",
      "electricity_consumption_kwh": 535.5
    },
    {
      "household_size": 7,
      "previous_usage_kwh": 622.8,
      "temperature_c": 38.8,
      "appliance_count": 13,
      "season": "Summer",
      "electricity_consumption_kwh": 901.4
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 451.2,
      "temperature_c": 37.0,
      "appliance_count": 10,
      "season": "Summer",
      "electricity_consumption_kwh": 593.5
    },
    {
      "household_size": 8,
      "previous_usage_kwh": 676.7,
      "temperature_c": 30.2,
      "appliance_count": 12,
      "season": "Monsoon",
      "electricity_consumption_kwh": 647.6
    },
    {
      "household_size": 1,
      "previous_usage_kwh": 261.1,
      "temperature_c": 19.7,
      "appliance_count": 9,
      "season": "Winter",
      "electricity_consumption_kwh": 271.8
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 487.5,
      "temperature_c": 13.2,
      "appliance_count": 11,
      "season": "Winter",
      "electricity_consumption_kwh": 508.9
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 392.5,
      "temperature_c": 11.3,
      "appliance_count": 11,
      "season": "Winter",
      "electricity_consumption_kwh": 477.8
    },
    {
      "household_size": 5,
      "previous_usage_kwh": 379.6,
      "temperature_c": 19.5,
      "appliance_count": 7,
      "season": "Winter",
      "electricity_consumption_kwh": 358.0
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 305.4,
      "temperature_c": 28.2,
      "appliance_count": 6,
      "season": "Spring",
      "electricity_consumption_kwh": 286.7
    },
    {
      "household_size": 7,
      "previous_usage_kwh": 581.1,
      "temperature_c": 38.6,
      "appliance_count": 11,
      "season": "Summer",
      "electricity_consumption_kwh": 807.8
    },
    {
      "household_size": 5,
      "previous_usage_kwh": 496.9,
      "temperature_c": 21.7,
      "appliance_count": 11,
      "season": "Spring",
      "electricity_consumption_kwh": 491.5
    },
    {
      "household_size": 5,
      "previous_usage_kwh": 553.9,
      "temperature_c": 39.7,
      "appliance_count": 11,
      "season": "Summer",
      "electricity_consumption_kwh": 819.1
    },
    {
      "household_size": 5,
      "previous_usage_kwh": 443.2,
      "temperature_c": 19.1,
      "appliance_count": 10,
      "season": "Winter",
      "electricity_consumption_kwh": 493.9
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 381.7,
      "temperature_c": 36.4,
      "appliance_count": 8,
      "season": "Summer",
      "electricity_consumption_kwh": 503.9
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 375.6,
      "temperature_c": 30.6,
      "appliance_count": 9,
      "season": "Spring",
      "electricity_consumption_kwh": 386.4
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 440.5,
      "temperature_c": 33.8,
      "appliance_count": 9,
      "season": "Summer",
      "electricity_consumption_kwh": 567.8
    },
    {
      "household_size": 2,
      "previous_usage_kwh": 318.7,
      "temperature_c": 29.9,
      "appliance_count": 7,
      "season": "Monsoon",
      "electricity_consumption_kwh": 360.3
    },
    {
      "household_size": 7,
      "previous_usage_kwh": 700.4,
      "temperature_c": 28.2,
      "appliance_count": 17,
      "season": "Monsoon",
      "electricity_consumption_kwh": 701.7
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 366.7,
      "temperature_c": 23.9,
      "appliance_count": 9,
      "season": "Winter",
      "electricity_consumption_kwh": 395.6
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 357.6,
      "temperature_c": 14.0,
      "appliance_count": 8,
      "season": "Winter",
      "electricity_consumption_kwh": 412.4
    },
    {
      "household_size": 5,
      "previous_usage_kwh": 381.4,
      "temperature_c": 38.0,
      "appliance_count": 7,
      "season": "Summer",
      "electricity_consumption_kwh": 617.1
    },
    {
      "household_size": 5,
      "previous_usage_kwh": 601.5,
      "temperature_c": 35.5,
      "appliance_count": 13,
      "season": "Summer",
      "electricity_consumption_kwh": 722.5
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 389.5,
      "temperature_c": 29.7,
      "appliance_count": 9,
      "season": "Monsoon",
      "electricity_consumption_kwh": 418.7
    },
    {
      "household_size": 2,
      "previous_usage_kwh": 278.7,
      "temperature_c": 27.7,
      "appliance_count": 5,
      "season": "Spring",
      "electricity_consumption_kwh": 247.9
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 374.0,
      "temperature_c": 27.4,
      "appliance_count": 7,
      "season": "Monsoon",
      "electricity_consumption_kwh": 347.3
    },
    {
      "household_size": 7,
      "previous_usage_kwh": 699.0,
      "temperature_c": 26.0,
      "appliance_count": 15,
      "season": "Monsoon",
      "electricity_consumption_kwh": 672.7
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 481.4,
      "temperature_c": 23.5,
      "appliance_count": 13,
      "season": "Spring",
      "electricity_consumption_kwh": 495.7
    },
    {
      "household_size": 6,
      "previous_usage_kwh": 490.2,
      "temperature_c": 27.7,
      "appliance_count": 10,
      "season": "Spring",
      "electricity_consumption_kwh": 478.7
    },
    {
      "household_size": 1,
      "previous_usage_kwh": 244.3,
      "temperature_c": 38.3,
      "appliance_count": 5,
      "season": "Summer",
      "electricity_consumption_kwh": 384.1
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 405.5,
      "temperature_c": 17.8,
      "appliance_count": 9,
      "season": "Winter",
      "electricity_consumption_kwh": 400.6
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 418.6,
      "temperature_c": 40.2,
      "appliance_count": 9,
      "season": "Summer",
      "electricity_consumption_kwh": 683.8
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 359.0,
      "temperature_c": 34.8,
      "appliance_count": 6,
      "season": "Summer",
      "electricity_consumption_kwh": 462.1
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 424.1,
      "temperature_c": 34.6,
      "appliance_count": 9,
      "season": "Summer",
      "electricity_consumption_kwh": 542.0
    },
    {
      "household_size": 2,
      "previous_usage_kwh": 359.7,
      "temperature_c": 28.0,
      "appliance_count": 8,
      "season": "Summer",
      "electricity_consumption_kwh": 362.7
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 435.9,
      "temperature_c": 34.6,
      "appliance_count": 8,
      "season": "Summer",
      "electricity_consumption_kwh": 532.9
    },
    {
      "household_size": 6,
      "previous_usage_kwh": 526.6,
      "temperature_c": 16.4,
      "appliance_count": 12,
      "season": "Winter",
      "electricity_consumption_kwh": 558.4
    },
    {
      "household_size": 5,
      "previous_usage_kwh": 494.1,
      "temperature_c": 33.4,
      "appliance_count": 12,
      "season": "Monsoon",
      "electricity_consumption_kwh": 581.7
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 280.1,
      "temperature_c": 21.8,
      "appliance_count": 6,
      "season": "Winter",
      "electricity_consumption_kwh": 317.1
    },
    {
      "household_size": 2,
      "previous_usage_kwh": 272.0,
      "temperature_c": 27.1,
      "appliance_count": 4,
      "season": "Monsoon",
      "electricity_consumption_kwh": 226.7
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 331.2,
      "temperature_c": 29.4,
      "appliance_count": 7,
      "season": "Monsoon",
      "electricity_consumption_kwh": 358.3
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 373.6,
      "temperature_c": 16.0,
      "appliance_count": 7,
      "season": "Winter",
      "electricity_consumption_kwh": 377.0
    },
    {
      "household_size": 5,
      "previous_usage_kwh": 406.6,
      "temperature_c": 19.5,
      "appliance_count": 9,
      "season": "Winter",
      "electricity_consumption_kwh": 410.1
    },
    {
      "household_size": 2,
      "previous_usage_kwh": 303.8,
      "temperature_c": 26.4,
      "appliance_count": 8,
      "season": "Monsoon",
      "electricity_consumption_kwh": 281.6
    },
    {
      "household_size": 5,
      "previous_usage_kwh": 437.0,
      "temperature_c": 32.7,
      "appliance_count": 9,
      "season": "Summer",
      "electricity_consumption_kwh": 558.8
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 245.3,
      "temperature_c": 28.8,
      "appliance_count": 5,
      "season": "Monsoon",
      "electricity_consumption_kwh": 246.7
    },
    {
      "household_size": 5,
      "previous_usage_kwh": 466.6,
      "temperature_c": 28.0,
      "appliance_count": 10,
      "season": "Monsoon",
      "electricity_consumption_kwh": 448.1
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 359.4,
      "temperature_c": 25.4,
      "appliance_count": 8,
      "season": "Monsoon",
      "electricity_consumption_kwh": 341.4
    },
    {
      "household_size": 2,
      "previous_usage_kwh": 264.1,
      "temperature_c": 14.3,
      "appliance_count": 6,
      "season": "Winter",
      "electricity_consumption_kwh": 311.1
    },
    {
      "household_size": 1,
      "previous_usage_kwh": 192.2,
      "temperature_c": 37.1,
      "appliance_count": 5,
      "season": "Summer",
      "electricity_consumption_kwh": 340.3
    },
    {
      "household_size": 6,
      "previous_usage_kwh": 449.3,
      "temperature_c": 23.5,
      "appliance_count": 8,
      "season": "Monsoon",
      "electricity_consumption_kwh": 445.8
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 472.1,
      "temperature_c": 22.1,
      "appliance_count": 13,
      "season": "Winter",
      "electricity_consumption_kwh": 507.2
    },
    {
      "household_size": 5,
      "previous_usage_kwh": 457.4,
      "temperature_c": 35.5,
      "appliance_count": 8,
      "season": "Summer",
      "electricity_consumption_kwh": 553.9
    },
    {
      "household_size": 5,
      "previous_usage_kwh": 444.8,
      "temperature_c": 27.9,
      "appliance_count": 11,
      "season": "Monsoon",
      "electricity_consumption_kwh": 444.8
    },
    {
      "household_size": 7,
      "previous_usage_kwh": 586.0,
      "temperature_c": 16.7,
      "appliance_count": 14,
      "season": "Winter",
      "electricity_consumption_kwh": 634.9
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 300.6,
      "temperature_c": 28.1,
      "appliance_count": 5,
      "season": "Spring",
      "electricity_consumption_kwh": 268.3
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 278.7,
      "temperature_c": 25.4,
      "appliance_count": 5,
      "season": "Spring",
      "electricity_consumption_kwh": 256.1
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 419.7,
      "temperature_c": 24.8,
      "appliance_count": 11,
      "season": "Spring",
      "electricity_consumption_kwh": 431.3
    },
    {
      "household_size": 7,
      "previous_usage_kwh": 529.7,
      "temperature_c": 20.4,
      "appliance_count": 11,
      "season": "Winter",
      "electricity_consumption_kwh": 547.5
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 418.4,
      "temperature_c": 27.9,
      "appliance_count": 11,
      "season": "Spring",
      "electricity_consumption_kwh": 427.3
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 509.7,
      "temperature_c": 37.7,
      "appliance_count": 9,
      "season": "Summer",
      "electricity_consumption_kwh": 713.9
    },
    {
      "household_size": 6,
      "previous_usage_kwh": 531.6,
      "temperature_c": 33.4,
      "appliance_count": 9,
      "season": "Monsoon",
      "electricity_consumption_kwh": 582.4
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 408.7,
      "temperature_c": 32.3,
      "appliance_count": 8,
      "season": "Summer",
      "electricity_consumption_kwh": 489.2
    },
    {
      "household_size": 8,
      "previous_usage_kwh": 644.9,
      "temperature_c": 22.8,
      "appliance_count": 14,
      "season": "Monsoon",
      "electricity_consumption_kwh": 662.7
    },
    {
      "household_size": 2,
      "previous_usage_kwh": 267.7,
      "temperature_c": 38.7,
      "appliance_count": 4,
      "season": "Summer",
      "electricity_consumption_kwh": 475.9
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 410.4,
      "temperature_c": 27.9,
      "appliance_count": 7,
      "season": "Monsoon",
      "electricity_consumption_kwh": 352.2
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 317.3,
      "temperature_c": 19.6,
      "appliance_count": 9,
      "season": "Winter",
      "electricity_consumption_kwh": 367.0
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 228.4,
      "temperature_c": 17.3,
      "appliance_count": 4,
      "season": "Winter",
      "electricity_consumption_kwh": 245.3
    },
    {
      "household_size": 5,
      "previous_usage_kwh": 400.3,
      "temperature_c": 29.0,
      "appliance_count": 8,
      "season": "Spring",
      "electricity_consumption_kwh": 418.8
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 383.7,
      "temperature_c": 29.3,
      "appliance_count": 6,
      "season": "Monsoon",
      "electricity_consumption_kwh": 385.2
    },
    {
      "household_size": 7,
      "previous_usage_kwh": 601.1,
      "temperature_c": 28.8,
      "appliance_count": 14,
      "season": "Monsoon",
      "electricity_consumption_kwh": 625.1
    },
    {
      "household_size": 6,
      "previous_usage_kwh": 486.7,
      "temperature_c": 33.6,
      "appliance_count": 8,
      "season": "Monsoon",
      "electricity_consumption_kwh": 545.8
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 365.8,
      "temperature_c": 22.0,
      "appliance_count": 9,
      "season": "Spring",
      "electricity_consumption_kwh": 329.7
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 364.0,
      "temperature_c": 21.9,
      "appliance_count": 6,
      "season": "Winter",
      "electricity_consumption_kwh": 389.6
    },
    {
      "household_size": 3,
      "previous_usage_kwh": 296.6,
      "temperature_c": 34.0,
      "appliance_count": 5,
      "season": "Summer",
      "electricity_consumption_kwh": 405.5
    },
    {
      "household_size": 4,
      "previous_usage_kwh": 383.7,
      "temperature_c": 25.0,
      "appliance_count": 9,
      "season": "Monsoon",
      "electricity_consumption_kwh": 401.2
    }
  ]
};
