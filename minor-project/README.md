# FairGhar: Is This House Fairly Priced?

FairGhar helps Bengaluru home buyers check whether a seller's asking price is reasonable compared to historical listings of similar size, configuration, and locality.

## Problem
Home buyers often see an asking price without knowing whether it is a bargain, typical for the area, or overpriced. A single-number ML prediction is also misleading on its own because housing prices vary widely even within the same locality.

## What Makes FairGhar Different
- **Calibrated fairness band**: Instead of only giving a point estimate, FairGhar builds a range using the **10th to 90th percentile of cross-validated training errors** (`[-56.12 L, +44.56 L]`), achieving **79.84% empirical coverage** on the held-out test set.
- **Honest uncertainty for rare areas**: Locations with fewer than 10 training rows are grouped into `"other"` inside the scikit-learn pipeline and receive a **low-confidence** notice with **no fairness verdict**.
- **Transparent explanations**: Displays the linear regression coefficients and 5 similar training listings alongside the verdict.

## Tech Stack (and Why Each Tool Was Chosen)
- **Frontend**:
  - **React + Vite**: Fast component-based UI and instant dev server / production bundling.
  - **Plain CSS**: Zero-runtime styling overhead, full control over responsive layout and custom range bar.
  - **Recharts**: Declarative React charts for Data Insights and Model Performance tabs.
  - **Fetch API**: Built-in browser HTTP client for calling FastAPI endpoints without extra dependencies.
- **Backend**:
  - **Python**: Standard ecosystem for data science and ML pipelines.
  - **FastAPI**: Typed, high-performance REST API with automatic OpenAPI docs and lifespan startup hooks.
  - **Uvicorn**: Lightweight ASGI server for running FastAPI locally.
  - **Pydantic**: Strict request/response validation and clear error messages for bad inputs.
- **ML**:
  - **pandas & NumPy**: Data cleaning, range parsing, and numeric array operations.
  - **scikit-learn**: End-to-end `Pipeline`, `ColumnTransformer`, `OneHotEncoder`, `TransformedTargetRegressor`, `KFold` cross-validation, and regression models.
  - **joblib**: Efficient serialization/deserialization of the fitted scikit-learn pipeline and metadata.
- **Data & Reports**:
  - **kagglehub**: Reproducible dataset download from Kaggle (`amitabhajoy/bengaluru-house-price-data`).
  - **Matplotlib & Seaborn**: Static publication-ready EDA and evaluation figures in `backend/reports/figures/`.
- **Testing & Tools**:
  - **pytest & FastAPI TestClient**: Unit tests for cleaning/prediction and integration tests for HTTP endpoints.
  - **venv, npm, Git**: Isolated Python/Node environments and version control.
  - **No database**: Every check is stateless; nothing needs to be stored per user.

## System Flow
```mermaid
flowchart LR
    A[kagglehub CSV] --> B[data.py: Clean & Filter]
    B --> C[train.py: 80/20 Split + 5-Fold CV]
    C --> D[fairghar_pipeline.joblib + metrics/insights JSON]
    D --> E[FastAPI Startup Load]
    F[React UI] -->|GET /areas, /insights, /metrics| E
    F -->|POST /check-price| E
    E -->|Verdict + Range + Coefficients + 5 Similar Listings| F
```

## Setup & Run Commands

### 1. Backend Setup & Training
```powershell
cd backend
python -m venv venv
.\venv\Scripts\pip install -r requirements.txt
.\venv\Scripts\python -m src.train
```

### 2. Run Backend Tests
```powershell
cd backend
.\venv\Scripts\python -m pytest -v
```

### 3. Run Backend API Server
```powershell
cd backend
.\venv\Scripts\uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### 4. Frontend Setup & Run
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` in your browser.

## Results Summary
- **Raw dataset**: 13,320 rows -> **11,927 clean rows** after removing missing values/non-sqft units (120), duplicates (530), `< 300 sqft/BHK` (734), and `bath > BHK + 2` (9).
- **80/20 Split** (`random_state=42`): 9,541 training rows, 2,386 test rows.
- **5-Fold CV & Test Comparison**:
  - `median_baseline`: CV RMSE 151.54 L, Test RMSE 166.86 L, Test R² -0.076
  - `numeric_only`: CV RMSE 115.41 L, Test RMSE 125.36 L, Test R² 0.393
  - `linear_with_location` (**selected**): CV MAE 44.63 L, CV RMSE 112.18 L, CV R² 0.407 | Test MAE 45.91 L, Test RMSE 120.13 L, Test R² 0.442
  - `log_linear_with_location`: CV MAE 37.08 L, CV RMSE 114.65 L, CV R² 0.381 | Test MAE 37.42 L, Test RMSE 143.65 L, Test R² 0.203
- **Fairness Range Coverage**: **79.84%** of test-set prices fall within `[predicted - 56.12 L, predicted + 44.56 L]`.

## Limitations
- **Project / educational purpose only**: FairGhar is a portfolio/project tool—do not entirely depend on it for real estate or financial decisions.
- **Property age is not in the data**: Older resale flats and brand-new luxury apartments in the same area cannot be distinguished by age.
- **Listing prices, not sale prices**: Data comes from historical online listings, not registered transaction deeds or a formal appraisal.
- **Missing micro-features**: Floor number, furnishing, facing, builder brand, and exact street/metro proximity are absent.
- **Additive error band**: An additive lakh band is wider relative to budget homes and tighter for luxury homes.
