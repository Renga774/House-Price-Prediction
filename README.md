# 🏠 House Price Prediction — End-to-End Machine Learning Project

An end-to-end, beginner-friendly Machine Learning project that predicts residential house sale prices (`SalePrice` in USD) using **real property sales data** from the **Ames Housing Dataset** (1,460 houses sold in Ames, Iowa). Built with clean, modular Python code, an exploratory Jupyter Notebook, automated evaluation artifacts, and an interactive Streamlit web application.

---
## 🚀 Live Demo

Try the deployed application here:

[House Price Prediction – Live App](https://house-price-prediction-iwsaj9gfequymsb3u5ze66.streamlit.app/)

## 1. Project Overview

Predicting real estate prices is a classic regression problem where both physical attributes (living space, build quality, basement size, garage capacity) and location (neighborhood) determine market value. This project walks through every stage of a real-world machine learning workflow—from collecting raw public housing data and handling missing values to comparing three regression models and deploying the winning model in a web UI.

Key highlights:
- **Real Public Dataset:** 1,460 residential property sales (`81` raw columns) from the Ames Housing Dataset (`house_prices` on OpenML).
- **Clean Modular Pipeline:** Dedicated Python modules in `src/` for data collection, preprocessing, model evaluation, Joblib persistence, and automated chart/report export.
- **Best Model:** **Random Forest Regressor** achieved **Test R² = 0.8986**, **MAE = $18,114.56**, and **RMSE = $27,882.60** on 292 unseen test homes.
- **Interactive Deployment:** A simple Streamlit app (`app.py`) lets anyone input 11 house details and get an instant price prediction compared against the dataset median.

---

## 2. Problem Statement

Accurately estimating a house's sale price is difficult with manual rules of thumb because pricing depends on complex, non-linear combinations of build quality, usable square footage, lot size, age, and neighborhood desirability. Homebuyers, sellers, and real estate analysts need an objective, data-driven regression model trained on historical sales records to produce reliable price estimates from property characteristics.

---

## 3. Project Objectives

- **Collect and inspect real data:** Load the Ames Housing dataset with Pandas and examine its dimensions, data types, and summary statistics.
- **Clean data systematically:** Diagnose and handle missing values across 19 raw columns, remove identifier columns (`Id`), and verify data integrity.
- **Explore price drivers (EDA):** Quantify correlations and visualize relationships between house features, neighborhoods, and `SalePrice` using Matplotlib and Seaborn.
- **Prepare model-ready features:** Select 11 practical, user-friendly features, apply one-hot encoding to categorical columns, and perform an 80/20 train-test split.
- **Train and compare three models:** Evaluate **Linear Regression**, **Decision Tree Regressor**, and **Random Forest Regressor** on unseen test data using **MAE**, **RMSE**, and **R²**.
- **Persist and deploy:** Save the best model with **Joblib**, automatically generate reproducible reports/charts in `outputs/`, and serve predictions via **Streamlit**.

---

## 4. Dataset Information

- **Dataset Name:** Ames Housing Dataset (`house_prices`, OpenML version 1)
- **Original Source:** Compiled by Dean De Cock (2011) from the Ames, Iowa City Assessor's Office and stored locally at [`data/house_prices.csv`](data/house_prices.csv)
- **Dimensions:** `1,460` rows × `81` columns (`43` `object`, `35` `int64`, `3` `float64`)
- **Target Variable:** `SalePrice` (USD) — Median: `$163,000`, Mean: `$180,921.20`, Range: `$34,900` to `$755,000`

### Selected Input Features (11 Features)

| Feature | Type | Description | Dataset Range / Values |
| --- | --- | --- | --- |
| `GrLivArea` | Numeric | Above-ground living area (sq ft) | 334 – 5,642 (Median: 1,464) |
| `LotArea` | Numeric | Total lot size (sq ft) | 1,300 – 215,245 (Median: 9,478) |
| `TotalBsmtSF` | Numeric | Total basement area (sq ft) | 0 – 6,110 (Median: 991) |
| `BedroomAbvGr` | Numeric | Bedrooms above ground | 0 – 8 (Median: 3) |
| `FullBath` | Numeric | Full bathrooms above ground | 0 – 3 (Median: 2) |
| `OverallQual` | Numeric | Overall material and finish quality (1–10) | 1 – 10 (Median: 6) |
| `YearBuilt` | Numeric | Original construction year | 1872 – 2010 (Median: 1973) |
| `GarageCars` | Numeric | Garage capacity (number of cars) | 0 – 4 (Median: 2) |
| `Neighborhood` | Categorical | Physical location within Ames, Iowa | 25 neighborhoods (e.g., `CollgCr`, `NAmes`, `NoRidge`) |
| `GarageType` | Categorical | Garage placement type | 7 values (`Attchd`, `Detchd`, `BuiltIn`, `Basment`, `CarPort`, `2Types`, `None`) |
| `CentralAir` | Categorical | Central air conditioning | `Y` (Yes), `N` (No) |

---

## 5. Technologies Used

| Category | Tools & Libraries | Purpose |
| --- | --- | --- |
| **Language** | Python | Core programming language |
| **Data Manipulation** | NumPy, Pandas | Loading CSVs, cleaning missing values, feature selection, one-hot encoding |
| **Visualization** | Matplotlib, Seaborn | Exploratory data charts, feature importance plot, actual vs. predicted plot |
| **Machine Learning** | Scikit-learn (`>=1.4.0`) | Dataset retrieval (`fetch_openml`), train-test split, 3 regression models, metrics |
| **Model Persistence** | Joblib | Saving and loading the trained model and feature schema |
| **Web Application** | Streamlit | Interactive web interface for real-time price prediction |
| **Interactive Analysis** | Jupyter Notebook | Step-by-step documented analysis with inline outputs and charts |

---

## 6. Project Workflow

1. **Data Collection:** Fetch the Ames Housing dataset from OpenML and store it locally in `data/house_prices.csv` (`src/data_loader.py`).
2. **Data Loading:** Load the CSV into a Pandas DataFrame.
3. **Initial Inspection:** Check shape (`1,460 × 81`), column data types, and summary statistics (`describe()`).
4. **Missing Value Handling:** Inspect 19 columns with missing data and apply domain-appropriate imputation or column removal.
5. **Data Cleaning:** Drop the `Id` column, verify zero duplicate rows, and ensure positive `SalePrice` and `GrLivArea`.
6. **Exploratory Data Analysis (EDA):** Analyze target skewness, feature correlations, and neighborhood price differences.
7. **Data Visualization:** Generate 9 EDA and diagnostic charts inside `notebooks/house_price_prediction.ipynb`.
8. **Feature Selection:** Retain the 11 intuitive numeric and categorical features plus `SalePrice`.
9. **Categorical Encoding:** Apply one-hot encoding (`pd.get_dummies(..., drop_first=True, dtype=int)`), expanding 11 input features into 39 numeric columns.
10. **Train-Test Split:** Split into 80% training (`1,168` rows) and 20% testing (`292` rows) with `random_state=42`.
11. **Model Training:** Train Linear Regression, Decision Tree Regressor, and Random Forest Regressor on the training split.
12. **Model Evaluation:** Compare all three models on the unseen test split using MAE, RMSE, and R².
13. **Best Model Selection:** Select the highest-performing model (`Random Forest Regressor`).
14. **Model Persistence & Outputs:** Save the compressed model bundle with Joblib (`models/house_price_model.joblib`) and export CSVs, text metrics, and PNG charts to `outputs/`.
15. **Web Deployment:** Serve predictions through the Streamlit app (`app.py`).

---

## 7. Data Cleaning and Preprocessing

All cleaning and encoding steps are implemented cleanly in [`src/preprocessing.py`](src/preprocessing.py):

- **High-Missing Column Removal (`>40%` missing):** Dropped `6` sparse columns (`Alley`, `MasVnrType`, `FireplaceQu`, `PoolQC`, `Fence`, `MiscFeature`).
- **Domain-Aware Categorical Imputation:** Missing values in garage and basement text columns (including `GarageType`, which had `81` missing entries) were filled with `"None"` because missing entries indicate the house has no garage or basement. The single missing value in `Electrical` was filled with the mode.
- **Median Numeric Imputation:** Remaining numeric columns with missing values (`LotFrontage` with `259`, `GarageYrBlt` with `81`, and `MasVnrArea` with `8`) were filled with each column's median to resist distortion from outliers.
- **Basic Cleaning:** Removed the `Id` identifier column, verified `0` duplicate rows, and filtered for `SalePrice > 0` and `GrLivArea > 0`, leaving `1,460` rows × `74` clean columns with `0` remaining missing values.
- **One-Hot Encoding & Inference Alignment:** During training, `encode_categorical_features()` transforms `Neighborhood`, `GarageType`, and `CentralAir` into `0/1` columns with `drop_first=True` to avoid multicollinearity in Linear Regression (`39` input columns total). During single-house prediction in Streamlit, `prepare_single_input()` encodes with `drop_first=False` and aligns columns via `.reindex(columns=feature_columns, fill_value=0)` so even reference categories (`Blmngtn`, `2Types`, `N`) map cleanly without mismatch.

---

## 8. Exploratory Data Analysis (EDA)

Exploring the cleaned Ames Housing dataset in [`notebooks/house_price_prediction.ipynb`](notebooks/house_price_prediction.ipynb) revealed three main patterns:

- **Right-Skewed Price Distribution:** Most homes sell between `$129,975` (25th percentile) and `$214,000` (75th percentile), with a median of `$163,000`, mean of `$180,921.20`, and a long upper tail extending up to `$755,000`.
- **Strongest Numeric Correlations with `SalePrice`:**
  - `OverallQual`: **0.79**
  - `GrLivArea`: **0.71**
  - `GarageCars`: **0.64**
  - `TotalBsmtSF`: **0.61**
  - `FullBath`: **0.56**
  - `YearBuilt`: **0.52**
  - `LotArea`: **0.26**
  - `BedroomAbvGr`: **0.17**
- **Strong Location Premium:** Median sale prices vary more than 3× across the 25 Ames neighborhoods—from `$315,000` (`NridgHt`), `$301,500` (`NoRidge`), and `$278,000` (`StoneBr`) down to `$106,000` (`BrDale`), `$103,000` (`IDOTRR`), and `$88,000` (`MeadowV`).

---

## 9. Data Visualization

The notebook [`notebooks/house_price_prediction.ipynb`](notebooks/house_price_prediction.ipynb) includes **9 Matplotlib and Seaborn charts** covering missing values, target distribution, feature correlation heatmap, living area vs. price scatter plot, quality boxplots, top 10 neighborhoods, model comparison bars, actual vs. predicted scatter, and feature importances.

When `src/train_model.py` runs, it automatically exports the two core model evaluation visualizations as standalone PNG files inside `outputs/`:

### Visualizations

#### Actual vs Predicted House Prices

![Actual vs Predicted House Prices](outputs/actual_vs_predicted.png)

- **What this chart shows:** A scatter plot comparing actual sale prices (`x`-axis) against `Random Forest Regressor` predictions (`y`-axis) across all `292` test houses, alongside the dashed red diagonal (`y = x`) representing exact predictions.
- **Importance in the project:** Visually validates model reliability across typical price tiers (`$100k–$350k`, where points cluster tightly along `y = x`) while revealing under-prediction bias on rare high-value luxury properties above `$500k`.

#### Feature Importance (Random Forest)

![Random Forest Feature Importance](outputs/feature_importance.png)

- **What this chart shows:** A horizontal bar chart ranking the top 10 encoded features by relative variance-reduction importance inside the trained 100-tree `Random Forest Regressor`.
- **Importance in the project:** Opens up the ensemble "black box" for stakeholders and interviewers, proving the model relies on sensible real-estate fundamentals—build quality and square footage—rather than spurious noise.

---

## 10. Machine Learning Models

Only three regression models were trained in [`src/train_model.py`](src/train_model.py) so their behavior can be compared clearly:

1. **Linear Regression (`LinearRegression()`):** Learns a weighted linear equation across the 39 encoded features. Fast, interpretable, and low-variance, but assumes purely linear, additive effects.
2. **Decision Tree Regressor (`DecisionTreeRegressor(random_state=42)`):** Splits houses recursively using if/else feature thresholds. Captures non-linear interactions easily, but an unconstrained tree tends to memorize training noise.
3. **Random Forest Regressor (`RandomForestRegressor(n_estimators=100, random_state=42)`):** Trains 100 Decision Trees on bootstrap samples and random feature subsets, averaging their predictions to dramatically cut overfitting and variance.

---

## 11. Model Evaluation and Performance Comparison

All models were evaluated on the exact same held-out test set (`292` unseen houses) using three standard regression metrics:
- **MAE (Mean Absolute Error):** Average absolute dollar difference between actual and predicted prices (easy to interpret in USD; lower is better).
- **RMSE (Root Mean Squared Error):** Square root of the mean squared errors; penalizes large errors more heavily than MAE (lower is better).
- **R² Score (Coefficient of Determination):** Share of price variance explained by the model (`1.0` is perfect; higher is better).

| Model | Train R² | Test MAE | Test RMSE | Test R² |
| --- | ---: | ---: | ---: | ---: |
| **Random Forest Regressor** | 0.9777 | **$18,114.56** | **$27,882.60** | **0.8986** |
| **Linear Regression** | 0.8141 | $22,123.00 | $35,851.86 | 0.8324 |
| **Decision Tree Regressor** | 1.0000 | $26,034.57 | $40,693.92 | 0.7841 |

---

## 12. Best Model Selection

**Selected Best Model:** **Random Forest Regressor**

- **Lowest Error & Highest Fit:** Random Forest leads on every test metric, cutting Test MAE by **$4,008.44** and Test RMSE by **$7,969.26** compared to Linear Regression, while explaining **89.86%** of test price variance (`R² = 0.8986`).
- **Bias–Variance Trade-Off Demonstrated:**
  - `Decision Tree Regressor` achieved `Train R² = 1.0000` (complete memorization) but dropped to `Test R² = 0.7841`, showing classic **overfitting**.
  - `Linear Regression` generalized consistently (`Train R² = 0.8141`, `Test R² = 0.8324`) but missed non-linear pricing interactions.
  - `Random Forest Regressor` reduced variance by averaging 100 trees, delivering the strongest generalization.
- The winning model bundle (along with feature columns, UI metadata, and metrics) is saved with `joblib.dump(..., compress=3)` to [`models/house_price_model.joblib`](models/house_price_model.joblib).

---

## 13. Feature Importance Analysis

Inspecting `feature_importances_` from the saved `Random Forest Regressor` shows the top 10 features driving price predictions:

| Rank | Feature | Importance Score | Share |
| ---: | --- | ---: | ---: |
| 1 | `OverallQual` | 0.5773 | 57.7% |
| 2 | `GrLivArea` | 0.1680 | 16.8% |
| 3 | `TotalBsmtSF` | 0.0852 | 8.5% |
| 4 | `LotArea` | 0.0422 | 4.2% |
| 5 | `YearBuilt` | 0.0404 | 4.0% |
| 6 | `GarageCars` | 0.0250 | 2.5% |
| 7 | `FullBath` | 0.0111 | 1.1% |
| 8 | `BedroomAbvGr` | 0.0078 | 0.8% |
| 9 | `Neighborhood_NoRidge` | 0.0061 | 0.6% |
| 10 | `CentralAir_Y` | 0.0061 | 0.6% |

Together, **build quality (`OverallQual`)** and **usable square footage (`GrLivArea` + `TotalBsmtSF`)** account for **83.0%** of total split importance, while lot size, construction year, garage capacity, bathrooms, bedrooms, premium neighborhoods, and central air provide fine-grained adjustments.

---

## 14. Actual vs Predicted Price Analysis

From the 292 test-set predictions exported to [`outputs/predictions.csv`](outputs/predictions.csv):

- **Actual Test Price Range:** `$35,311` to `$755,000`
- **Predicted Test Price Range:** `$59,315.00` to `$645,856.45`
- **Median Absolute Error vs. MAE & RMSE:** Half of all test predictions are within **$10,466.82** of the true sale price (`Median Absolute Error = $10,466.82`), noticeably smaller than `MAE ($18,114.56)` and `RMSE ($27,882.60)`. This confirms high accuracy on standard residential properties while highlighting that a handful of high-priced outlier homes create the gap between MAE and RMSE.

---

## 15. Project Outputs

Running `python src/train_model.py` automatically saves the trained model artifact and all five evaluation outputs:

| File | Description |
| --- | --- |
| [`models/house_price_model.joblib`](models/house_price_model.joblib) | Compressed Joblib bundle containing the trained `Random Forest Regressor`, `39` feature column names, input ranges, and metrics |
| [`outputs/model_comparison.csv`](outputs/model_comparison.csv) | Train R², Test MAE, Test RMSE, and Test R² for all three models |
| [`outputs/predictions.csv`](outputs/predictions.csv) | `Actual_Price`, `Predicted_Price`, `Error`, and `Absolute_Error` for all 292 test houses |
| [`outputs/feature_importance.png`](outputs/feature_importance.png) | Bar chart of the top 10 Random Forest feature importances |
| [`outputs/actual_vs_predicted.png`](outputs/actual_vs_predicted.png) | Scatter plot comparing actual vs. predicted prices on the test set |
| [`outputs/model_metrics.txt`](outputs/model_metrics.txt) | Plain-text summary of the winning model, test sample count, and comparison table |

---

## 16. Streamlit Web Application

The interactive web application in [`app.py`](app.py) makes the saved model accessible to end users:

- **Fast Cached Loading:** Uses `@st.cache_resource` to load `models/house_price_model.joblib` once across user interactions.
- **Structured Input Form:** Uses `st.form` organized into two clean columns (**Size & Rooms** and **Quality, Garage & Location**) with dataset-grounded bounds (`min`, `median`, `max`) and friendly labels for all 25 Ames neighborhoods, 7 garage types, and central air conditioning.
- **Safe Prediction Pipeline:** Calls `prepare_single_input()` from `src/preprocessing.py` to convert the single user record into the exact 39-column layout expected by the Random Forest model.
- **Clear Output & Transparency:** Displays the estimated USD price with `st.metric` (including difference vs. the `$163,000` dataset median) plus an expandable test-set comparison table.

---

## 17. Project Folder Structure

```text
House Price Prediction/
├── app.py                              # Streamlit web application for live price prediction
├── data/
│   └── house_prices.csv                # Real Ames Housing dataset (1,460 rows × 81 columns)
├── models/
│   └── house_price_model.joblib        # Saved best model bundle (Random Forest + metadata)
├── notebooks/
│   └── house_price_prediction.ipynb    # Executed step-by-step Jupyter Notebook (9 charts)
├── outputs/
│   ├── actual_vs_predicted.png         # Scatter plot of actual vs predicted test prices
│   ├── feature_importance.png          # Top 10 Random Forest feature importances chart
│   ├── model_comparison.csv            # MAE, RMSE, and R² comparison across 3 models
│   ├── model_metrics.txt               # Winning model name and test evaluation summary
│   └── predictions.csv                 # Actual vs predicted prices on the 292 test houses
├── src/
│   ├── __init__.py                     # Package marker
│   ├── data_loader.py                  # Collects from OpenML & loads CSV with Pandas
│   ├── preprocessing.py                # Cleans missing values, encodes, splits, aligns inputs
│   └── train_model.py                  # Trains 3 models, selects best, saves model & outputs/
├── .gitignore                          # Python, Jupyter, virtualenv, and OS ignores
├── INTERVIEW_PREPARATION.md            # Interview Q&A, math intuition, and code cheat sheet
├── README.md                           # Project documentation
└── requirements.txt                    # Python package dependencies
```

---

## 18. Installation and Setup

1. **Clone or open the project folder:**
   ```bash
   cd "House Price Prediction"
   ```

2. **Create and activate a virtual environment (recommended):**
   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 19. How to Run the Project

1. **Train all three models, save the best model, and regenerate `outputs/`:**
   ```bash
   python src/train_model.py
   ```

2. **Launch the Streamlit web application:**
   ```bash
   streamlit run app.py
   ```

3. **Open and explore the Jupyter Notebook:**
   ```bash
   jupyter notebook notebooks/house_price_prediction.ipynb
   ```

*(Optional)* To test dataset collection and loading independently:
```bash
python src/data_loader.py
```

---

## 20. Key Findings

- **Tree ensembles outperform linear and single-tree baselines on tabular housing data:** Averaging 100 trees boosted Test R² from `0.7841` (Decision Tree) and `0.8324` (Linear Regression) to `0.8986` (Random Forest).
- **Overfitting vs. generalization is clearly observable:** An unconstrained Decision Tree reached `1.0000` on training data yet produced the worst test RMSE (`$40,693.92`), confirming why test-set evaluation is essential.
- **Quality and living area drive valuation:** `OverallQual` (`57.7%`) and `GrLivArea` (`16.8%`) dominate Random Forest splits, aligning closely with real estate domain knowledge.

---

## 21. Limitations

- **Regional and Historical Scope:** The Ames Housing data reflects residential sales in Ames, Iowa from 2006–2010; predictions cannot be applied directly to other cities or current inflation-adjusted markets without retraining on local, recent data.
- **Tree Extrapolation Ceiling:** Decision Trees and Random Forests predict averages of observed training leaves, so they cannot extrapolate above the highest training `SalePrice` (`$755,000`), causing conservative predictions on ultra-luxury homes.
- **Beginner Preprocessing Structure:** Missing-value imputation and `pd.get_dummies` run cleanly before `train_test_split` for readability, rather than inside a Scikit-learn `Pipeline` + `ColumnTransformer`.
- **Simplified Feature Subset:** Selecting 11 features keeps the Streamlit UI practical, omitting secondary details like kitchen quality (`KitchenQual`), remodel year (`YearRemodAdd`), or exterior condition.

---

## 22. Future Improvements

- Wrap imputation (`SimpleImputer`) and encoding (`OneHotEncoder(handle_unknown="ignore")`) inside a Scikit-learn `ColumnTransformer` and `Pipeline` fitted strictly on `X_train` to guarantee zero data leakage and graceful handling of unseen categories.
- Tune Random Forest hyperparameters (`n_estimators`, `max_depth`, `min_samples_leaf`) with `GridSearchCV` or `RandomizedSearchCV` using k-fold cross-validation.
- Incorporate additional high-signal Ames features such as `KitchenQual`, `YearRemodAdd`, and `ExterQual`.
- Add prediction intervals (e.g., quantile range across trees in the Random Forest) or SHAP explanations inside the Streamlit app.

---

## 23. Interview Preparation

For a complete, interview-ready walkthrough—including a 30-second elevator pitch, plain-English explanations of MAE vs. RMSE vs. R², why `drop_first=True` during training pairs with `drop_first=False` during single-row inference, why tree models do not require feature scaling, and Q&A—read [`INTERVIEW_PREPARATION.md`](INTERVIEW_PREPARATION.md).
