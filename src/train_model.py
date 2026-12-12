"""Steps 11, 12, 13, and 14: Train three regression models, compare them with
MAE, RMSE, and R2, select the best model, and save it using Joblib.
"""

from pathlib import Path
import sys
from typing import Dict, List, Tuple
import joblib
import matplotlib
matplotlib.use("Agg")  # Save charts cleanly to files without opening a GUI window
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

# Ensure the project root is on sys.path whether run as a script or a module
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_dataset
from src.preprocessing import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    SELECTED_FEATURES,
    get_feature_metadata,
    prepare_train_test_data,
)

DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "house_price_model.joblib"
DEFAULT_OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def build_models() -> Dict[str, object]:
    """Step 11: Create the three required regression models."""
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(random_state=42),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=100, random_state=42),
    }


def train_and_evaluate(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Train all three models and evaluate them using MAE, RMSE, and R2."""
    models = build_models()
    results: List[Dict] = []
    trained_models: Dict[str, object] = {}

    for model_name, model in models.items():
        # Train on the training split only
        model.fit(X_train, y_train)
        trained_models[model_name] = model

        # Predict on both train and test sets to check generalization
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)

        # Step 12: Calculate MAE, RMSE, and R2 on the test set
        mae = mean_absolute_error(y_test, y_test_pred)
        rmse = root_mean_squared_error(y_test, y_test_pred)
        test_r2 = r2_score(y_test, y_test_pred)
        train_r2 = r2_score(y_train, y_train_pred)

        results.append({
            "Model": model_name,
            "Train R2": round(float(train_r2), 4),
            "Test MAE": round(float(mae), 2),
            "Test RMSE": round(float(rmse), 2),
            "Test R2": round(float(test_r2), 4),
        })

    results_df = pd.DataFrame(results).sort_values(by="Test R2", ascending=False).reset_index(drop=True)
    return results_df, trained_models


def save_best_model(
    best_model_name: str,
    best_model: object,
    feature_columns: List[str],
    results_df: pd.DataFrame,
    metadata: Dict,
    dataset_rows: int,
    train_rows: int,
    test_rows: int,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> Path:
    """Step 14: Save the best model and its feature schema using Joblib."""
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    artifact = {
        "model": best_model,
        "model_name": best_model_name,
        "feature_columns": feature_columns,
        "selected_features": SELECTED_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "categorical_options": metadata["categorical_options"],
        "numeric_ranges": metadata["numeric_ranges"],
        "median_sale_price": metadata["median_sale_price"],
        "mean_sale_price": metadata["mean_sale_price"],
        "metrics": results_df.to_dict(orient="records"),
        "dataset_info": {
            "total_rows": dataset_rows,
            "train_rows": train_rows,
            "test_rows": test_rows,
        },
    }

    # compress=3 keeps the saved Random Forest file small with identical predictions
    joblib.dump(artifact, model_path, compress=3)
    return model_path


def save_feature_importance_chart(
    rf_model: object,
    feature_columns: List[str],
    chart_path: Path,
    top_n: int = 10,
) -> None:
    """Save a horizontal bar chart of the top Random Forest feature importances."""
    sns.set_theme(style="whitegrid")
    importances = (
        pd.Series(rf_model.feature_importances_, index=feature_columns)
        .sort_values(ascending=False)
        .head(top_n)
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(x=importances.values, y=importances.index, color="#2A9D8F", ax=ax)
    ax.set_title(f"Top {top_n} Most Important Features (Random Forest)")
    ax.set_xlabel("Relative Feature Importance")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)


def save_actual_vs_predicted_chart(
    y_test: pd.Series,
    y_pred: pd.Series,
    model_name: str,
    chart_path: Path,
) -> None:
    """Save a scatter plot comparing actual test prices with model predictions."""
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(x=y_test, y=y_pred, alpha=0.7, color="#264653", ax=ax)

    min_val = min(float(y_test.min()), float(y_pred.min()))
    max_val = max(float(y_test.max()), float(y_pred.max()))
    ax.plot(
        [min_val, max_val],
        [min_val, max_val],
        color="#E76F51",
        linestyle="--",
        linewidth=2,
        label="Perfect Prediction (y = x)",
    )
    ax.set_title(f"{model_name}: Actual vs Predicted Sale Price (Test Set)")
    ax.set_xlabel("Actual Sale Price (USD)")
    ax.set_ylabel("Predicted Sale Price (USD)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)


def save_training_outputs(
    results_df: pd.DataFrame,
    trained_models: Dict[str, object],
    best_model_name: str,
    best_model: object,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feature_columns: List[str],
    output_dir: Path = DEFAULT_OUTPUTS_DIR,
) -> Path:
    """Generate and save CSV reports, evaluation charts, and metrics summary to outputs/."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Save model comparison metrics table
    results_df.to_csv(output_dir / "model_comparison.csv", index=False)

    # 2. Save actual vs predicted prices on the test dataset
    y_pred_best = pd.Series(best_model.predict(X_test), index=y_test.index)
    error = y_test.values - y_pred_best.values
    predictions_df = pd.DataFrame({
        "Actual_Price": y_test.values,
        "Predicted_Price": y_pred_best.round(2).values,
        "Error": error.round(2),
        "Absolute_Error": abs(error).round(2),
    })
    predictions_df.to_csv(output_dir / "predictions.csv", index=False)

    # 3. Save Random Forest feature importance chart
    rf_model = trained_models.get("Random Forest Regressor", best_model)
    save_feature_importance_chart(
        rf_model=rf_model,
        feature_columns=feature_columns,
        chart_path=output_dir / "feature_importance.png",
    )

    # 4. Save actual vs predicted scatter plot
    save_actual_vs_predicted_chart(
        y_test=y_test,
        y_pred=y_pred_best,
        model_name=best_model_name,
        chart_path=output_dir / "actual_vs_predicted.png",
    )

    # 5. Save best model name and evaluation metrics summary
    best_row = results_df.iloc[0]
    metrics_lines = [
        "House Price Prediction - Best Model Evaluation Metrics",
        "=" * 54,
        f"Best Model: {best_model_name}",
        f"Test Samples: {len(y_test)}",
        "",
        "Best Model Metrics:",
        f"- Train R2:  {best_row['Train R2']:.4f}",
        f"- Test MAE:  ${best_row['Test MAE']:,.2f}",
        f"- Test RMSE: ${best_row['Test RMSE']:,.2f}",
        f"- Test R2:   {best_row['Test R2']:.4f}",
        "",
        "All Models (Test Set Comparison):",
        results_df.to_string(index=False),
        "",
    ]
    (output_dir / "model_metrics.txt").write_text("\n".join(metrics_lines), encoding="utf-8")

    return output_dir


def run_training_pipeline(
    model_path: Path = DEFAULT_MODEL_PATH,
    output_dir: Path = DEFAULT_OUTPUTS_DIR,
) -> pd.DataFrame:
    """Run the end-to-end training pipeline from loading data to saving the best model and outputs."""
    df = load_dataset()
    X_train, X_test, y_train, y_test, df_selected = prepare_train_test_data(df)
    metadata = get_feature_metadata(df_selected)

    results_df, trained_models = train_and_evaluate(X_train, X_test, y_train, y_test)

    # Step 13: Select the best model based on highest Test R2 (and lowest Test RMSE)
    best_model_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_model_name]

    saved_path = save_best_model(
        best_model_name=best_model_name,
        best_model=best_model,
        feature_columns=X_train.columns.tolist(),
        results_df=results_df,
        metadata=metadata,
        dataset_rows=len(df_selected),
        train_rows=len(X_train),
        test_rows=len(X_test),
        model_path=model_path,
    )

    saved_outputs_dir = save_training_outputs(
        results_df=results_df,
        trained_models=trained_models,
        best_model_name=best_model_name,
        best_model=best_model,
        X_test=X_test,
        y_test=y_test,
        feature_columns=X_train.columns.tolist(),
        output_dir=output_dir,
    )

    print("\n--- Model Comparison Results (Test Set) ---")
    print(results_df.to_string(index=False))
    print(f"\nBest Model Selected: {best_model_name}")
    print(f"Saved model artifact to: {saved_path}")
    print(f"Saved training outputs to: {saved_outputs_dir}")
    return results_df


if __name__ == "__main__":
    run_training_pipeline()
