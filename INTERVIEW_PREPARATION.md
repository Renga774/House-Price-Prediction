# Interview Preparation Guide — House Price Prediction Project

This guide helps you confidently explain every design choice, metric, and line of code in this project during a technical or data science interview.

---

## 1. 30-Second Elevator Pitch

> "I built an end-to-end Machine Learning project that predicts residential house sale prices using the real Ames Housing dataset (1,460 houses, 81 raw features). I cleaned missing values and duplicates with Pandas, explored price drivers with Matplotlib and Seaborn, selected 11 intuitive features like living area, overall quality, bedrooms, bathrooms, and neighborhood, and one-hot encoded the categorical columns. After splitting 80/20 into train and test sets, I trained and compared Linear Regression, Decision Tree Regressor, and Random Forest Regressor using MAE, RMSE, and R². Random Forest performed best with an R² of 0.8986 and MAE of about $18,115 on unseen test houses, so I saved it with Joblib and deployed a simple Streamlit app for real-time predictions."

---

## 2. Step-by-Step Walkthrough (What We Did & Why)

### Steps 1–3: Data Collection & Inspection (`src/data_loader.py`)
- **Dataset:** Ames Housing (`house_prices` from OpenML, compiled by Dean De Cock, 2011).
- **Size:** `1,460` rows × `81` columns (`43` `object`/text columns, `35` `int64`, `3` `float64`).
- **Why inspect `shape`, `dtypes`, and `describe()` first?** To spot data types, scale differences, and missing values before writing any model code.

### Steps 4–5: Missing Values & Data Cleaning (`clean_dataset` in `src/preprocessing.py`)
1. **Dropped 6 columns with >40% missing values:** `Alley`, `MasVnrType`, `FireplaceQu`, `PoolQC`, `Fence`, `MiscFeature`.
2. **Filled garage/basement text columns with `'None'`:** In this dataset, `NaN` in columns like `GarageType` (81 missing) or `BsmtQual` (37 missing) actually means the house has *no* garage or basement—not a measurement error.
3. **Filled remaining text column (`Electrical`, 1 missing) with the mode** (most frequent value).
4. **Filled remaining numeric columns (`LotFrontage` 259 missing, `GarageYrBlt` 81 missing, `MasVnrArea` 8 missing) with the median.**
   - *Why median instead of mean?* House-related numbers like lot frontage can be right-skewed with outliers; the median is robust against extreme values.
5. **Basic cleaning:** Dropped `Id` (an identifier with no predictive meaning), checked duplicates (`0` found), and kept only rows with positive `SalePrice` and `GrLivArea`.
   - Result: `1,460` rows × `74` clean columns, `0` remaining missing values.

### Steps 6–7: Exploratory Data Analysis (`notebooks/house_price_prediction.ipynb`)
Key findings from the charts:
- `SalePrice` is right-skewed (median $163,000, mean $180,921, range $34,900 to $755,000).
- `OverallQual` and `GrLivArea` show the strongest positive correlation with `SalePrice`.
- Location (`Neighborhood`) strongly impacts price—neighborhoods like `NoRidge` and `NridgHt` have much higher median prices than areas like `IDOTRR` or `MeadowV`.

### Step 8: Feature Selection (`select_features` in `src/preprocessing.py`)
Selected **11 intuitive features** that users actually know when valuing a house:
- **Numeric (8):** `GrLivArea`, `LotArea`, `TotalBsmtSF`, `BedroomAbvGr`, `FullBath`, `OverallQual`, `YearBuilt`, `GarageCars`
- **Categorical (3):** `Neighborhood`, `GarageType`, `CentralAir`

*Why not use all 73 features?* Fewer, meaningful features reduce noise, keep the project beginner-friendly, and make the Streamlit form practical for users.

### Step 9: Categorical Encoding (`encode_categorical_features`)
- Used **One-Hot Encoding** via `pd.get_dummies(df_selected, columns=CATEGORICAL_FEATURES, drop_first=True, dtype=int)`.
- Turned `11` input features into `39` numerical columns (`+ 1` target `SalePrice` = `40` columns before splitting `X` and `y`).
- *Why `drop_first=True`?* Dropping one reference category per categorical column avoids redundant/collinear columns (the "dummy variable trap"), which prevents instability in Linear Regression.
- *Why `prepare_single_input` uses `drop_first=False`?* When predicting on **1 row** in Streamlit, `drop_first=True` would drop the *only* category present in that single row! Instead, we run `drop_first=False` and then call `.reindex(columns=feature_columns, fill_value=0)` so the single row aligns cleanly with the `39` training columns.

### Step 10: Train-Test Split (`prepare_train_test_data`)
- Split `80%` train (`1,168` rows) and `20%` test (`292` rows) using `train_test_split(..., test_size=0.2, random_state=42)`.
- *Why?* Evaluating on data the model has never seen tests real generalization rather than memorization.

### Steps 11–13: Training, Comparison & Model Selection (`src/train_model.py`)

Observed results on the 292 test houses:

| Model | Train R² | Test MAE | Test RMSE | Test R² |
| --- | ---: | ---: | ---: | ---: |
| **Random Forest Regressor** | 0.9777 | $18,114.56 | $27,882.60 | **0.8986** |
| **Linear Regression** | 0.8141 | $22,123.00 | $35,851.86 | 0.8324 |
| **Decision Tree Regressor** | 1.0000 | $26,034.57 | $40,693.92 | 0.7841 |

**Why did Random Forest win?**
- **Linear Regression** assumes straight-line additive effects (`Test R² = 0.8324`), so it misses non-linear pricing interactions (for example, large area *plus* top quality in premium neighborhoods).
- **Decision Tree Regressor** got `Train R² = 1.0000` (perfect memorization) but dropped to `Test R² = 0.7841`. Without depth limits, a single tree **overfits** noise in the training set.
- **Random Forest Regressor** builds 100 Decision Trees on random bootstrap samples and random feature subsets, then averages their predictions. Averaging reduces variance/overfitting and improves test R² to `0.8986`.

### Steps 14–15: Saving with Joblib & Streamlit App (`app.py`)
- Saved a single dictionary artifact (`models/house_price_model.joblib`, ~2.06 MB with `compress=3`) containing the trained model, `feature_columns`, category options, numeric ranges, and evaluation metrics.
- `app.py` loads the model once with `@st.cache_resource` so predictions happen instantly without reloading the `.joblib` file on every button click.

---

## 3. Common Technical Interview Questions & Answers

**Q1. What is the difference between MAE, RMSE, and R²?**
- **MAE (Mean Absolute Error):** Average of `|actual - predicted|`. Easy to interpret in dollars ($18,114.56 means predictions are off by ~$18.1k on average).
- **RMSE (Root Mean Squared Error):** Square root of the average squared error ($27,882.60). Because errors are squared before averaging, RMSE penalizes large mistakes much more heavily than MAE. That's why RMSE is noticeably higher than MAE here—a few expensive houses had larger errors.
- **R² (Coefficient of Determination):** Measures how much of the variance in `SalePrice` the model explains compared to just predicting the average price. `0.8986` means ~89.9% of price variation in unseen test houses is explained.

**Q2. Why didn't you apply feature scaling (`StandardScaler`)?**
- Decision Trees and Random Forests split data on feature thresholds (e.g., `GrLivArea <= 1500`), so scaling features does not change their splits or predictions at all.
- Ordinary Least Squares (`LinearRegression`) also produces the exact same predictions and R² before and after linear feature scaling. Scaling becomes important when using regularized linear models (`Ridge`, `Lasso`) or distance-based models (`KNN`, `SVM`, Neural Networks).

**Q3. Why is `Train R² = 1.0000` for Decision Tree a red flag?**
- It shows **overfitting** (high variance). The tree grew deep enough to put almost every training house into its own leaf, memorizing noise instead of general patterns. On unseen houses, error jumped (Test RMSE = $40,693.92).

**Q4. Did your preprocessing introduce any data leakage, and how would you improve it for production?**
- In this beginner version, missing-value medians and `pd.get_dummies` were applied before `train_test_split`. While none of the 11 selected features (`GrLivArea`, `LotArea`, etc.) actually had missing values filled by median (`GarageType`'s 81 missing values were filled with constant `'None'`), in a production pipeline it is best practice to use Scikit-learn's `Pipeline` + `ColumnTransformer` + `SimpleImputer` + `OneHotEncoder(handle_unknown="ignore")` fitted **only on `X_train`**. That prevents any test-set leakage and safely handles brand-new categories at prediction time.

**Q5. How do you make sure the Streamlit app sends columns in the exact order the model expects?**
- During training, we save `X_train.columns.tolist()` inside `models/house_price_model.joblib`. At prediction time, `prepare_single_input()` in `src/preprocessing.py` encodes the user's inputs and runs `.reindex(columns=feature_columns, fill_value=0)` so the exact 39 columns match in name and order.

**Q6. What would be your next steps to improve accuracy further?**
1. Tune Random Forest hyperparameters (`max_depth`, `min_samples_leaf`, `n_estimators`) using Cross-Validation (`GridSearchCV` or `RandomizedSearchCV`).
2. Add more domain features like `YearRemodAdd` (remodel year) or `KitchenQual` (kitchen quality).
3. Wrap preprocessing and modeling inside a Scikit-learn `Pipeline` + `ColumnTransformer`.
