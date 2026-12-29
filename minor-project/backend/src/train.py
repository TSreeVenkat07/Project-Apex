"""Model training, cross-validation comparison, evaluation, and reporting for FairGhar."""

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.data import CLEAN_CSV, run_data_pipeline
from src.download_data import download_bengaluru_data
from src.transformers import LocationGrouper, LogTransformer

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

PIPELINE_PATH = MODELS_DIR / "fairghar_pipeline.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
INSIGHTS_PATH = MODELS_DIR / "insights.json"

FEATURE_COLS = ["location", "total_sqft", "bhk", "bath"]
NUMERIC_COLS = ["total_sqft", "bhk", "bath"]
TARGET_COL = "price"


def build_candidate_models() -> dict[str, tuple[Any, bool]]:
    """Return candidate pipelines mapped to (estimator, is_log_target)."""
    location_pipe = Pipeline(
        [
            ("grouper", LocationGrouper(min_count=10)),
            (
                "ohe",
                OneHotEncoder(
                    handle_unknown="ignore",
                    drop="first",
                    sparse_output=False,
                ),
            ),
        ]
    )

    median_baseline = Pipeline(
        [
            ("prep", ColumnTransformer([("num", "passthrough", NUMERIC_COLS)])),
            ("reg", DummyRegressor(strategy="median")),
        ]
    )

    numeric_only = Pipeline(
        [
            ("prep", ColumnTransformer([("num", "passthrough", NUMERIC_COLS)])),
            ("reg", LinearRegression()),
        ]
    )

    linear_with_location = Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [
                        ("loc", location_pipe, ["location"]),
                        ("num", "passthrough", NUMERIC_COLS),
                    ]
                ),
            ),
            ("reg", LinearRegression()),
        ]
    )

    log_prep = ColumnTransformer(
        [
            ("loc", location_pipe, ["location"]),
            ("log_sqft", LogTransformer(), ["total_sqft"]),
            ("num_other", "passthrough", ["bhk", "bath"]),
        ]
    )
    log_linear_with_location = TransformedTargetRegressor(
        regressor=Pipeline([("prep", log_prep), ("reg", LinearRegression())]),
        func=np.log,
        inverse_func=np.exp,
    )

    return {
        "median_baseline": (median_baseline, False),
        "numeric_only": (numeric_only, False),
        "linear_with_location": (linear_with_location, False),
        "log_linear_with_location": (log_linear_with_location, True),
    }


def compute_regression_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, float]:
    """Compute MAE, RMSE, and R2."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return {"mae": round(mae, 4), "rmse": round(rmse, 4), "r2": round(r2, 4)}


def generate_figures(
    clean_df: pd.DataFrame,
    y_test: pd.Series,
    y_test_pred: np.ndarray,
    best_model_name: str,
) -> None:
    """Generate and save EDA and evaluation figures."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Correlation heatmap
    fig, ax = plt.subplots(figsize=(7, 5))
    corr = clean_df[["total_sqft", "bhk", "bath", "price"]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="Blues", ax=ax)
    ax.set_title("Feature Correlation Heatmap")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # 2. Scatter plots (total_sqft vs price, bhk vs price)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sample_df = clean_df.sample(min(2500, len(clean_df)), random_state=42)
    axes[0].scatter(sample_df["total_sqft"], sample_df["price"], alpha=0.35, s=14)
    axes[0].set_xlabel("Total Sqft")
    axes[0].set_ylabel("Price (Lakhs)")
    axes[0].set_title("Total Sqft vs Price")

    sns.boxplot(x="bhk", y="price", data=clean_df[clean_df["bhk"] <= 6], ax=axes[1])
    axes[1].set_xlabel("BHK")
    axes[1].set_ylabel("Price (Lakhs)")
    axes[1].set_title("BHK vs Price (1-6 BHK)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "scatter_plots.png", dpi=150)
    plt.close(fig)

    # 3. Actual vs Predicted
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_test, y_test_pred, alpha=0.35, s=16)
    max_val = float(max(y_test.max(), y_test_pred.max()))
    ax.plot([0, max_val], [0, max_val], "r--", linewidth=1.5, label="Ideal (y = x)")
    ax.set_xlabel("Actual Price (Lakhs)")
    ax.set_ylabel("Predicted Price (Lakhs)")
    ax.set_title(f"Actual vs Predicted ({best_model_name})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    # 4. Residuals plot
    residuals = y_test.to_numpy() - y_test_pred
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(y_test_pred, residuals, alpha=0.35, s=16)
    ax.axhline(0, color="red", linestyle="--", linewidth=1.5)
    ax.set_xlabel("Predicted Price (Lakhs)")
    ax.set_ylabel("Residual (Actual - Predicted, Lakhs)")
    ax.set_title(f"Residuals vs Predicted ({best_model_name})")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "residuals.png", dpi=150)
    plt.close(fig)


def build_insights(clean_df: pd.DataFrame) -> dict[str, Any]:
    """Compute summary statistics and chart-ready insights from clean data."""
    df = clean_df.copy()
    df["price_per_sqft"] = (df["price"] * 100000.0) / df["total_sqft"]

    # Top locations by listing count (min 15 listings for median price/sqft chart)
    loc_stats = (
        df.groupby("location")
        .agg(
            count=("price", "count"),
            median_price=("price", "median"),
            median_sqft=("total_sqft", "median"),
            median_ppsf=("price_per_sqft", "median"),
        )
        .reset_index()
    )

    top_by_count = (
        loc_stats.sort_values("count", ascending=False)
        .head(15)
        .round(2)
        .to_dict(orient="records")
    )

    top_expensive = (
        loc_stats[loc_stats["count"] >= 20]
        .sort_values("median_ppsf", ascending=False)
        .head(12)
        .round(2)
        .to_dict(orient="records")
    )

    bhk_dist = (
        df[df["bhk"] <= 6]
        .groupby("bhk")
        .agg(count=("price", "count"), median_price=("price", "median"))
        .reset_index()
        .round(2)
        .to_dict(orient="records")
    )

    # Price histogram bins
    bins = [0, 40, 60, 80, 100, 150, 250, 500, float("inf")]
    labels = ["<40L", "40-60L", "60-80L", "80-100L", "1-1.5Cr", "1.5-2.5Cr", "2.5-5Cr", "5Cr+"]
    df["price_band"] = pd.cut(df["price"], bins=bins, labels=labels, right=False)
    price_bands = (
        df["price_band"]
        .value_counts()
        .reindex(labels, fill_value=0)
        .reset_index()
    )
    price_bands.columns = ["band", "count"]

    # Sample scatter points for frontend chart
    scatter_sample = (
        df[df["price"] <= 500]
        .sample(min(300, len(df[df["price"] <= 500])), random_state=42)[
            ["total_sqft", "price", "bhk", "location"]
        ]
        .round(2)
        .to_dict(orient="records")
    )

    return {
        "summary": {
            "total_listings": int(len(df)),
            "unique_locations": int(df["location"].nunique()),
            "median_price_lakhs": round(float(df["price"].median()), 2),
            "median_sqft": round(float(df["total_sqft"].median()), 2),
            "median_price_per_sqft": round(float(df["price_per_sqft"].median()), 2),
        },
        "top_locations_by_count": top_by_count,
        "top_expensive_locations": top_expensive,
        "bhk_distribution": bhk_dist,
        "price_bands": price_bands.to_dict(orient="records"),
        "scatter_sample": scatter_sample,
    }


def write_reports(
    cleaning_summary: dict[str, Any] | None,
    comparison: list[dict[str, Any]],
    best_model_name: str,
    test_metrics: dict[str, float],
    err_p10: float,
    err_p90: float,
    test_coverage: float,
    test_df_eval: pd.DataFrame,
) -> None:
    """Write features.md, sample_predictions.csv, and evaluation_report.md."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. features.md
    cleaning_lines = ""
    if cleaning_summary:
        cleaning_lines = "\n".join(
            f"- **{s['step']}**: removed {s['rows_removed']} rows ({s['rows_before']} -> {s['rows_after']})"
            for s in cleaning_summary["steps"]
        )
    else:
        cleaning_lines = "- Loaded pre-cleaned `clean_house_data.csv`."

    features_md = f"""# FairGhar Feature Specification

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
{cleaning_lines}
"""
    (REPORTS_DIR / "features.md").write_text(features_md, encoding="utf-8")

    # 2. sample_predictions.csv (10 test rows)
    sample_10 = test_df_eval.head(10).copy()
    sample_10.to_csv(REPORTS_DIR / "sample_predictions.csv", index=False)

    # 3. evaluation_report.md
    comp_rows = "\n".join(
        f"| {row['model']} | {row['cv_mae']} | {row['cv_rmse']} | {row['cv_r2']} | {row['test_mae']} | {row['test_rmse']} | {row['test_r2']} |"
        for row in comparison
    )

    largest_errors = test_df_eval.reindex(
        test_df_eval["abs_error"].sort_values(ascending=False).index
    ).head(10)
    err_rows = "\n".join(
        f"| {r['location']} | {r['total_sqft']:.0f} | {int(r['bhk'])} | {int(r['bath'])} | {r['actual_price']:.2f} | {r['predicted_price']:.2f} | {r['abs_error']:.2f} |"
        for _, r in largest_errors.iterrows()
    )

    eval_md = f"""# FairGhar Model Evaluation Report

## Cross-Validation & Test Comparison
Selected best model by 5-fold CV RMSE on training data: **`{best_model_name}`**

| Model | CV MAE (L) | CV RMSE (L) | CV R2 | Test MAE (L) | Test RMSE (L) | Test R2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{comp_rows}

## Fairness Range Calibration
- **Method**: 10th to 90th percentile of 5-fold cross-validated training errors (`actual - predicted`).
- **10th percentile error**: `{err_p10:.2f}` Lakhs
- **90th percentile error**: `{err_p90:.2f}` Lakhs
- **Empirical Test Coverage**: **{test_coverage:.2f}%** of test-set prices fall inside `[max(0, predicted + p10), predicted + p90]`.

## Largest Test Errors (Top 10)
| Location | Sqft | BHK | Bath | Actual (L) | Predicted (L) | Abs Error (L) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{err_rows}

## Key Limitations
1. **Asking prices vs. sale prices**: The dataset contains historical online listing prices, not registered transaction prices.
2. **Missing property attributes**: **Property age** is not in the data, nor are floor number, furnishing, facing, builder reputation, or micro-location amenities.
3. **Heteroscedasticity on luxury homes**: High-value properties (> 3 Cr) have wider absolute errors, so an additive lakh range is conservative for budget homes and tighter for luxury homes.
4. **Rare locations (`"other"`)**: Locations with fewer than 10 training rows are grouped into `"other"` and receive a low-confidence notice with no fairness verdict.
"""
    (REPORTS_DIR / "evaluation_report.md").write_text(eval_md, encoding="utf-8")


def train_and_evaluate() -> dict[str, Any]:
    """Run full training, model selection, artifact saving, and reporting."""
    download_bengaluru_data()
    clean_df, cleaning_summary = run_data_pipeline()

    X = clean_df[FEATURE_COLS].copy()
    y = clean_df[TARGET_COL].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    candidates = build_candidate_models()

    comparison: list[dict[str, Any]] = []
    fitted_candidates: dict[str, Any] = {}
    oof_preds_map: dict[str, np.ndarray] = {}

    for name, (estimator, _) in candidates.items():
        oof_pred = cross_val_predict(estimator, X_train, y_train, cv=cv)
        cv_metrics = compute_regression_metrics(y_train.to_numpy(), oof_pred)

        estimator.fit(X_train, y_train)
        test_pred = estimator.predict(X_test)
        test_metrics = compute_regression_metrics(y_test.to_numpy(), test_pred)

        fitted_candidates[name] = estimator
        oof_preds_map[name] = oof_pred
        comparison.append(
            {
                "model": name,
                "cv_mae": cv_metrics["mae"],
                "cv_rmse": cv_metrics["rmse"],
                "cv_r2": cv_metrics["r2"],
                "test_mae": test_metrics["mae"],
                "test_rmse": test_metrics["rmse"],
                "test_r2": test_metrics["r2"],
            }
        )

    best_row = min(comparison, key=lambda r: r["cv_rmse"])
    best_model_name = best_row["model"]
    best_pipeline = fitted_candidates[best_model_name]
    best_is_log = candidates[best_model_name][1]
    best_oof = oof_preds_map[best_model_name]

    # Fairness range from 10th to 90th percentile of CV training errors
    cv_errors = y_train.to_numpy() - best_oof
    err_p10 = float(np.percentile(cv_errors, 10))
    err_p90 = float(np.percentile(cv_errors, 90))

    y_test_pred = best_pipeline.predict(X_test)
    lower_bounds = np.maximum(0.0, y_test_pred + err_p10)
    upper_bounds = y_test_pred + err_p90
    in_range = (y_test.to_numpy() >= lower_bounds) & (y_test.to_numpy() <= upper_bounds)
    test_coverage = float(np.mean(in_range) * 100.0)

    # Extract frequent locations learned inside the pipeline
    frequent_locations: list[str] = []
    if best_model_name in ("linear_with_location", "log_linear_with_location"):
        reg_pipe = (
            best_pipeline.regressor_
            if isinstance(best_pipeline, TransformedTargetRegressor)
            else best_pipeline
        )
        loc_grouper = reg_pipe.named_steps["prep"].named_transformers_["loc"].named_steps["grouper"]
        frequent_locations = sorted(loc_grouper.frequent_locations_)

    # Build evaluation dataframe for sample predictions and error analysis
    test_df_eval = X_test.copy().reset_index(drop=True)
    test_df_eval["actual_price"] = y_test.to_numpy()
    test_df_eval["predicted_price"] = np.round(y_test_pred, 2)
    test_df_eval["lower_bound"] = np.round(lower_bounds, 2)
    test_df_eval["upper_bound"] = np.round(upper_bounds, 2)
    test_df_eval["abs_error"] = np.round(
        np.abs(test_df_eval["actual_price"] - test_df_eval["predicted_price"]), 2
    )

    def _verdict(row: pd.Series) -> str:
        if row["location"] not in frequent_locations:
            return "Low confidence (no verdict)"
        if row["actual_price"] < row["lower_bound"]:
            return "Below range"
        if row["actual_price"] > row["upper_bound"]:
            return "Above range"
        return "Within range"

    test_df_eval["verdict"] = test_df_eval.apply(_verdict, axis=1)

    train_listings = X_train.copy().reset_index(drop=True)
    train_listings["price"] = y_train.to_numpy()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    artifact = {
        "pipeline": best_pipeline,
        "model_name": best_model_name,
        "is_log_target": best_is_log,
        "frequent_locations": frequent_locations,
        "err_p10": err_p10,
        "err_p90": err_p90,
        "train_listings": train_listings,
    }
    joblib.dump(artifact, PIPELINE_PATH)

    metrics_payload = {
        "best_model": best_model_name,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "frequent_locations_count": len(frequent_locations),
        "err_p10_lakhs": round(err_p10, 2),
        "err_p90_lakhs": round(err_p90, 2),
        "test_range_coverage_pct": round(test_coverage, 2),
        "best_test_metrics": {
            "mae": best_row["test_mae"],
            "rmse": best_row["test_rmse"],
            "r2": best_row["test_r2"],
        },
        "model_comparison": comparison,
        "cleaning_summary": cleaning_summary,
    }
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    insights_payload = build_insights(clean_df)
    INSIGHTS_PATH.write_text(json.dumps(insights_payload, indent=2), encoding="utf-8")

    generate_figures(clean_df, y_test, y_test_pred, best_model_name)
    write_reports(
        cleaning_summary=cleaning_summary,
        comparison=comparison,
        best_model_name=best_model_name,
        test_metrics=metrics_payload["best_test_metrics"],
        err_p10=err_p10,
        err_p90=err_p90,
        test_coverage=test_coverage,
        test_df_eval=test_df_eval,
    )

    print("\n=== Model Comparison (5-fold CV & Test) ===")
    for row in comparison:
        print(
            f"- {row['model']}: CV MAE={row['cv_mae']}, CV RMSE={row['cv_rmse']}, "
            f"CV R2={row['cv_r2']} | Test MAE={row['test_mae']}, "
            f"Test RMSE={row['test_rmse']}, Test R2={row['test_r2']}"
        )
    print(f"\nSelected best model: {best_model_name}")
    print(f"Fairness error band (10th-90th pct): [{err_p10:.2f}, {err_p90:.2f}] Lakhs")
    print(f"Test range coverage: {test_coverage:.2f}%")
    print(f"Saved model artifact to {PIPELINE_PATH}")

    return metrics_payload


if __name__ == "__main__":
    train_and_evaluate()
