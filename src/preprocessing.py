"""Steps 3, 4, 5, 8, 9, and 10: Data inspection, cleaning, feature selection,
categorical encoding, and train-test splitting.
"""

from typing import Dict, List, Tuple
import pandas as pd
from sklearn.model_selection import train_test_split

# Important, easy-to-understand house features selected in Step 8
NUMERIC_FEATURES: List[str] = [
    "GrLivArea",     # Above-ground living area in square feet
    "LotArea",       # Total lot size in square feet
    "TotalBsmtSF",   # Total basement area in square feet
    "BedroomAbvGr",  # Number of bedrooms above ground
    "FullBath",      # Number of full bathrooms above ground
    "OverallQual",   # Overall material and finish quality (1 to 10)
    "YearBuilt",     # Original construction year
    "GarageCars",    # Garage capacity (number of cars)
]

CATEGORICAL_FEATURES: List[str] = [
    "Neighborhood",  # Physical location within Ames, Iowa
    "GarageType",    # Garage location/type (Attached, Detached, None, etc.)
    "CentralAir",    # Central air conditioning (Y or N)
]

SELECTED_FEATURES: List[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN: str = "SalePrice"


def clean_dataset(df: pd.DataFrame, missing_threshold: float = 0.4) -> pd.DataFrame:
    """Handle missing values and perform basic data cleaning.

    Steps performed:
    1. Drop columns where more than 40% of values are missing.
    2. Fill missing values in garage/basement text columns with 'None'
       (in Ames Housing, missing means the house has no garage or basement).
    3. Fill remaining missing text columns with their most common value (mode).
    4. Fill remaining missing numeric columns with their median value.
    5. Drop the 'Id' column, remove duplicate rows, and ensure valid positive values.
    """
    cleaned = df.copy()

    # Step 4a: Drop columns with too many missing values (above 40%)
    high_missing_cols = [
        col for col in cleaned.columns
        if cleaned[col].isnull().mean() > missing_threshold
    ]
    cleaned = cleaned.drop(columns=high_missing_cols)

    # Step 4b: Handle remaining missing text (categorical) values
    for col in cleaned.select_dtypes(include="object").columns:
        if cleaned[col].isnull().any():
            if "Garage" in col or "Bsmt" in col:
                cleaned[col] = cleaned[col].fillna("None")
            else:
                cleaned[col] = cleaned[col].fillna(cleaned[col].mode()[0])

    # Step 4c: Handle remaining missing numeric values using the median
    for col in cleaned.select_dtypes(include="number").columns:
        if cleaned[col].isnull().any():
            cleaned[col] = cleaned[col].fillna(cleaned[col].median())

    # Step 5: Basic data cleaning
    if "Id" in cleaned.columns:
        cleaned = cleaned.drop(columns=["Id"])

    cleaned = cleaned.drop_duplicates()
    cleaned = cleaned[(cleaned["SalePrice"] > 0) & (cleaned["GrLivArea"] > 0)]
    cleaned = cleaned.reset_index(drop=True)

    return cleaned


def select_features(df: pd.DataFrame) -> pd.DataFrame:
    """Step 8: Keep only the selected important features and the target column."""
    columns_to_keep = SELECTED_FEATURES + [TARGET_COLUMN]
    return df[columns_to_keep].copy()


def encode_categorical_features(df_selected: pd.DataFrame) -> pd.DataFrame:
    """Step 9: Convert categorical columns into numerical 0/1 columns using one-hot encoding."""
    encoded = pd.get_dummies(
        df_selected,
        columns=CATEGORICAL_FEATURES,
        drop_first=True,
        dtype=int,
    )
    return encoded


def prepare_train_test_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    """Run the full preprocessing pipeline and split into training and testing sets.

    Returns:
        X_train, X_test, y_train, y_test, df_selected
    """
    df_clean = clean_dataset(df)
    df_selected = select_features(df_clean)
    df_encoded = encode_categorical_features(df_selected)

    X = df_encoded.drop(columns=[TARGET_COLUMN])
    y = df_encoded[TARGET_COLUMN]

    # Step 10: Split dataset into 80% training and 20% testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    return X_train, X_test, y_train, y_test, df_selected


def get_feature_metadata(df_selected: pd.DataFrame) -> Dict:
    """Collect category options and numeric ranges from the cleaned selected dataset.

    This metadata helps the Streamlit app validate user inputs and align columns.
    """
    categorical_options = {
        col: sorted(df_selected[col].unique().tolist())
        for col in CATEGORICAL_FEATURES
    }

    numeric_ranges = {}
    for col in NUMERIC_FEATURES:
        numeric_ranges[col] = {
            "min": int(df_selected[col].min()),
            "median": int(df_selected[col].median()),
            "max": int(df_selected[col].max()),
        }

    return {
        "categorical_options": categorical_options,
        "numeric_ranges": numeric_ranges,
        "median_sale_price": float(df_selected[TARGET_COLUMN].median()),
        "mean_sale_price": float(df_selected[TARGET_COLUMN].mean()),
    }


def prepare_single_input(user_input: dict, feature_columns: List[str]) -> pd.DataFrame:
    """Convert one dictionary of house details into a model-ready single-row DataFrame.

    Uses drop_first=False on the single row (so the chosen category is not dropped)
    and then aligns with the training feature_columns (missing columns become 0).
    """
    input_df = pd.DataFrame([user_input])
    input_encoded = pd.get_dummies(
        input_df,
        columns=CATEGORICAL_FEATURES,
        drop_first=False,
        dtype=int,
    )
    return input_encoded.reindex(columns=feature_columns, fill_value=0)

