# FairGhar Feature Specification

## Input Features
| Feature | Type | Source / Transformation | Notes |
| --- | --- | --- | --- |
| `location` | Categorical (string) | Stripped whitespace; locations with < 10 training rows grouped into `"other"` inside `LocationGrouper` | One-hot encoded (`drop="first"`, `handle_unknown="ignore"`) |
| `total_sqft` | Numeric (float) | Parsed from raw `total_sqft`; midpoint taken for ranges (`low - high`); non-sqft units dropped | Log-transformed (`ln(total_sqft)`) in the log-linear model |
| `bhk` | Numeric (int) | Extracted leading integer from `size` (e.g., `"2 BHK"`, `"4 Bedroom"`, `"1 RK"`) | Filtered to `total_sqft / bhk >= 300` |
| `bath` | Numeric (int) | Cleaned numeric bathroom count | Filtered to `bath <= bhk + 2` |

## Target Variable
| Target | Unit | Transformation |
| --- | --- | --- |
| `price` | Lakhs (INR 100,000) | Log-transformed (`ln(price)`) during training in `log_linear_with_location` via `TransformedTargetRegressor` |

## Data Cleaning Summary
- **Drop missing values & non-sqft units**: removed 120 rows (13320 -> 13200)
- **Remove duplicate rows**: removed 530 rows (13200 -> 12670)
- **Remove < 300 sqft per BHK**: removed 734 rows (12670 -> 11936)
- **Remove bath > BHK + 2**: removed 9 rows (11936 -> 11927)
