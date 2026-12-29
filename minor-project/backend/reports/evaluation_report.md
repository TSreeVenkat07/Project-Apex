# FairGhar Model Evaluation Report

## Cross-Validation & Test Comparison
Selected best model by 5-fold CV RMSE on training data: **`linear_with_location`**

| Model | CV MAE (L) | CV RMSE (L) | CV R2 | Test MAE (L) | Test RMSE (L) | Test R2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| median_baseline | 62.938 | 151.5449 | -0.082 | 65.6129 | 166.8609 | -0.076 |
| numeric_only | 45.9771 | 115.4064 | 0.3725 | 47.715 | 125.3637 | 0.3926 |
| linear_with_location | 44.6276 | 112.1764 | 0.4072 | 45.9093 | 120.1299 | 0.4423 |
| log_linear_with_location | 37.0846 | 114.6476 | 0.3807 | 37.4159 | 143.6463 | 0.2026 |

## Fairness Range Calibration
- **Method**: 10th to 90th percentile of 5-fold cross-validated training errors (`actual - predicted`).
- **10th percentile error**: `-56.12` Lakhs
- **90th percentile error**: `44.56` Lakhs
- **Empirical Test Coverage**: **79.84%** of test-set prices fall inside `[max(0, predicted + p10), predicted + p90]`.

## Largest Test Errors (Top 10)
| Location | Sqft | BHK | Bath | Actual (L) | Predicted (L) | Abs Error (L) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Doddabommasandra | 42000 | 9 | 8 | 175.00 | 2260.82 | 2085.82 |
| Sadashiva Nagar | 9600 | 5 | 7 | 2736.00 | 674.00 | 2062.00 |
| Bommenahalli | 2940 | 4 | 3 | 2250.00 | 212.34 | 2037.66 |
| Sadashiva Nagar | 7400 | 4 | 5 | 1850.00 | 496.42 | 1353.58 |
| Yemlur | 10000 | 5 | 5 | 1950.00 | 621.80 | 1328.20 |
| Rajaji Nagar | 12000 | 7 | 6 | 2200.00 | 873.30 | 1326.70 |
| Malleshwaram | 12000 | 7 | 7 | 2200.00 | 981.70 | 1218.30 |
| Indira Nagar | 2400 | 4 | 5 | 1250.00 | 356.18 | 893.82 |
| Ngef Layout | 2100 | 4 | 3 | 1000.00 | 172.27 | 827.73 |
| Rajaji Nagar | 7514 | 5 | 7 | 1500.00 | 692.25 | 807.75 |

## Key Limitations
1. **Asking prices vs. sale prices**: The dataset contains historical online listing prices, not registered transaction prices.
2. **Missing property attributes**: **Property age** is not in the data, nor are floor number, furnishing, facing, builder reputation, or micro-location amenities.
3. **Heteroscedasticity on luxury homes**: High-value properties (> 3 Cr) have wider absolute errors, so an additive lakh range is conservative for budget homes and tighter for luxury homes.
4. **Rare locations (`"other"`)**: Locations with fewer than 10 training rows are grouped into `"other"` and receive a low-confidence notice with no fairness verdict.
