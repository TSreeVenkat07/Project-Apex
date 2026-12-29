# FairGhar Technical Explanation

## 1. Purpose and Framing
FairGhar answers a practical question for Bengaluru home buyers: *given an area, total square footage, BHK, bathrooms, and a seller's asking price, is that asking price below, within, or above what similar historical listings suggest?*

Rather than presenting a single point prediction as "the true price," FairGhar frames the output as a **calibrated fairness range** paired with interpretable linear model coefficients and 5 comparable training listings.

## 2. Data Cleaning Pipeline (`backend/src/data.py`)
The raw Kaggle dataset (`Bengaluru_House_Data.csv`) contains 13,320 rows and 9 columns (`area_type`, `availability`, `location`, `size`, `society`, `total_sqft`, `bath`, `balcony`, `price`). Cleaning runs deterministically and logs rows removed at every stage:
1. **Parse `bhk` and `total_sqft`**: Extract the integer bedroom count from `size` (e.g., `"2 BHK"`, `"4 Bedroom"`, `"1 RK"`). For `total_sqft`, convert single numbers directly, take the midpoint of ranges like `"2100 - 2850"`, and drop non-sqft units (`Sq. Meter`, `Perch`, `Acres`, etc.) as well as missing core values. This removes **120 rows** (13,320 -> 13,200).
2. **Remove duplicates**: Drop **530 duplicate rows** (13,200 -> 12,670).
3. **Domain sanity filters**:
   - Remove properties with under 300 sq ft per BHK (**734 rows**, 12,670 -> 11,936).
   - Remove properties where `bath > bhk + 2` (**9 rows**, 11,936 -> 11,927).
4. **Output**: Save **11,927 clean rows** to `backend/data/clean_house_data.csv`.

## 3. Modeling & Pipeline Design (`backend/src/train.py`, `backend/src/transformers.py`)
We split the clean data 80/20 (`random_state=42`, 9,541 train / 2,386 test) and evaluate four candidate models using 5-fold cross-validation on the training set only:
1. `median_baseline`: `DummyRegressor(strategy="median")`
2. `numeric_only`: `LinearRegression` on `total_sqft`, `bhk`, `bath`
3. `linear_with_location`: `LocationGrouper(min_count=10)` -> `OneHotEncoder(drop="first", handle_unknown="ignore")` + `LinearRegression`
4. `log_linear_with_location`: Same location encoding + `ln(total_sqft)` + `TransformedTargetRegressor` with `ln(price)` / `exp()`

A key design detail is that **`LocationGrouper(min_count=10)` is learned inside the scikit-learn pipeline**. During `fit()`, it learns which localities have at least 10 rows in the current training fold; any rarer or unseen locality is mapped to `"other"` during `transform()`. This prevents data leakage from the test set or across CV folds.

### Model Selection Insight
On 5-fold CV, `log_linear_with_location` achieved lower MAE (37.08 L vs. 44.63 L), but `linear_with_location` achieved the lowest **CV RMSE (112.18 L vs. 114.65 L)** and highest **CV R² (0.407 vs. 0.381)**—and generalized much better on the test set (Test RMSE 120.13 L and Test R² 0.442 vs. 143.65 L and 0.203 for the log model, where `exp()` amplified errors on high-end properties). Therefore, `linear_with_location` was selected and saved via `joblib`.

## 4. Calibrated Fairness Range & Low-Confidence Handling (`backend/src/predict.py`)
To build the fairness interval:
- We collect out-of-fold CV predictions on the training set (`cross_val_predict`) and compute `cv_errors = y_train - oof_preds`.
- The **10th percentile** (`-56.12 L`) and **90th percentile** (`+44.56 L`) of these CV errors define the calibrated band around any new prediction: `[max(0, predicted - 56.12), predicted + 44.56]`.
- On the held-out test set, **79.84%** of actual prices fall inside this band—closely matching the theoretical 80% target.
- If the user enters `"other"` or an unlisted/rare locality (< 10 training rows), `low_confidence` is set to `True` and **no fairness verdict is issued**.
- For every request, the backend also extracts the exact linear regression coefficients (location shift, sq ft slope, BHK, bathrooms, intercept) and retrieves the **5 most similar training listings** by locality, area, BHK, and bathrooms.

## 5. API & Frontend Architecture
- **FastAPI (`backend/app/main.py`)** loads the `joblib` artifact, `metrics.json`, and `insights.json` once at startup via `lifespan`, exposes `GET /health`, `GET /areas`, `GET /insights`, `GET /metrics`, and `POST /check-price`, enforces Pydantic validation, and restricts CORS to `http://localhost:5173` and `http://127.0.0.1:5173`.
- **React + Vite (`frontend/src/`)** keeps all ML logic on the backend and provides three responsive tabs: **Check a Price** (searchable area combobox, range bar visual, lakhs/crores formatting, coefficient table, similar listings), **Data Insights** (Recharts visualizations), and **Model Performance** (CV/test comparison).
- **Disclaimer & Limitations**: Historical listing data is used (not registered sale prices), and **property age is not in the dataset**.
