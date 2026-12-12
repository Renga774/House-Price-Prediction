"""Step 15: Simple Streamlit application for predicting house prices.

Run with:
    streamlit run app.py
"""

from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

from src.preprocessing import prepare_single_input

# Path to the trained model saved in Step 14
MODEL_PATH = Path(__file__).resolve().parent / "models" / "house_price_model.joblib"

# Friendly display names for Ames, Iowa neighborhood codes
NEIGHBORHOOD_LABELS = {
    "Blmngtn": "Blmngtn - Bloomington Heights",
    "Blueste": "Blueste - Bluestem",
    "BrDale": "BrDale - Briardale",
    "BrkSide": "BrkSide - Brookside",
    "ClearCr": "ClearCr - Clear Creek",
    "CollgCr": "CollgCr - College Creek",
    "Crawfor": "Crawfor - Crawford",
    "Edwards": "Edwards - Edwards",
    "Gilbert": "Gilbert - Gilbert",
    "IDOTRR": "IDOTRR - Iowa DOT and Rail Road",
    "MeadowV": "MeadowV - Meadow Village",
    "Mitchel": "Mitchel - Mitchell",
    "NAmes": "NAmes - North Ames",
    "NPkVill": "NPkVill - Northpark Villa",
    "NWAmes": "NWAmes - Northwest Ames",
    "NoRidge": "NoRidge - Northridge",
    "NridgHt": "NridgHt - Northridge Heights",
    "OldTown": "OldTown - Old Town",
    "SWISU": "SWISU - South & West of ISU",
    "Sawyer": "Sawyer - Sawyer",
    "SawyerW": "SawyerW - Sawyer West",
    "Somerst": "Somerst - Somerset",
    "StoneBr": "StoneBr - Stone Brook",
    "Timber": "Timber - Timberland",
    "Veenker": "Veenker - Veenker",
}

GARAGE_TYPE_LABELS = {
    "Attchd": "Attchd - Attached to House",
    "Detchd": "Detchd - Detached from House",
    "BuiltIn": "BuiltIn - Built-In Garage",
    "Basment": "Basment - Basement Garage",
    "CarPort": "CarPort - Car Port",
    "2Types": "2Types - More Than One Type",
    "None": "None - No Garage",
}

CENTRAL_AIR_LABELS = {
    "Y": "Yes (Central Air Included)",
    "N": "No (No Central Air)",
}


@st.cache_resource
def load_model_artifact():
    """Load the saved Joblib model bundle once and cache it across reruns."""
    return joblib.load(MODEL_PATH)


def main():
    st.set_page_config(
        page_title="House Price Predictor",
        page_icon="🏠",
        layout="centered",
    )

    st.title("🏠 House Price Prediction App")
    st.write(
        "Enter the details of a house below to estimate its sale price in USD. "
        "Predictions are powered by a Machine Learning model trained on the real "
        "**Ames Housing Dataset** (1,460 houses)."
    )

    # Make sure the trained model file exists before showing the prediction form
    if not MODEL_PATH.exists():
        st.error(
            "Model file not found at `models/house_price_model.joblib`. "
            "Please run `python src/train_model.py` first to train and save the model."
        )
        st.stop()

    artifact = load_model_artifact()
    model = artifact["model"]
    feature_columns = artifact["feature_columns"]
    numeric_ranges = artifact["numeric_ranges"]
    categorical_options = artifact["categorical_options"]
    median_price = artifact["median_sale_price"]

    st.caption(
        f"Active Model: **{artifact['model_name']}** | "
        f"Training Houses: **{artifact['dataset_info']['train_rows']}** | "
        f"Test Houses: **{artifact['dataset_info']['test_rows']}**"
    )

    # Batch all user inputs inside a form so the page only predicts on button click
    with st.form("house_prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Size & Rooms")
            gr_liv_area = st.number_input(
                "Living Area (sq ft)",
                min_value=numeric_ranges["GrLivArea"]["min"],
                max_value=numeric_ranges["GrLivArea"]["max"],
                value=numeric_ranges["GrLivArea"]["median"],
                step=50,
            )
            lot_area = st.number_input(
                "Lot Area (sq ft)",
                min_value=numeric_ranges["LotArea"]["min"],
                max_value=numeric_ranges["LotArea"]["max"],
                value=numeric_ranges["LotArea"]["median"],
                step=250,
            )
            total_bsmt_sf = st.number_input(
                "Basement Area (sq ft)",
                min_value=numeric_ranges["TotalBsmtSF"]["min"],
                max_value=numeric_ranges["TotalBsmtSF"]["max"],
                value=numeric_ranges["TotalBsmtSF"]["median"],
                step=50,
            )
            bedrooms = st.number_input(
                "Bedrooms (Above Ground)",
                min_value=numeric_ranges["BedroomAbvGr"]["min"],
                max_value=numeric_ranges["BedroomAbvGr"]["max"],
                value=numeric_ranges["BedroomAbvGr"]["median"],
                step=1,
            )
            bathrooms = st.number_input(
                "Full Bathrooms",
                min_value=numeric_ranges["FullBath"]["min"],
                max_value=numeric_ranges["FullBath"]["max"],
                value=numeric_ranges["FullBath"]["median"],
                step=1,
            )

        with col2:
            st.subheader("Quality, Garage & Location")
            overall_qual = st.slider(
                "Overall Quality (1 = Very Poor, 10 = Very Excellent)",
                min_value=numeric_ranges["OverallQual"]["min"],
                max_value=numeric_ranges["OverallQual"]["max"],
                value=numeric_ranges["OverallQual"]["median"],
            )
            year_built = st.number_input(
                "Year Built",
                min_value=numeric_ranges["YearBuilt"]["min"],
                max_value=numeric_ranges["YearBuilt"]["max"],
                value=numeric_ranges["YearBuilt"]["median"],
                step=1,
            )
            garage_cars = st.number_input(
                "Garage Capacity (Cars)",
                min_value=numeric_ranges["GarageCars"]["min"],
                max_value=numeric_ranges["GarageCars"]["max"],
                value=numeric_ranges["GarageCars"]["median"],
                step=1,
            )
            garage_type = st.selectbox(
                "Garage Type",
                options=categorical_options["GarageType"],
                format_func=lambda code: GARAGE_TYPE_LABELS.get(code, code),
            )
            neighborhood = st.selectbox(
                "Neighborhood (Location)",
                options=categorical_options["Neighborhood"],
                format_func=lambda code: NEIGHBORHOOD_LABELS.get(code, code),
            )
            central_air = st.selectbox(
                "Central Air Conditioning",
                options=["Y", "N"],
                format_func=lambda code: CENTRAL_AIR_LABELS.get(code, code),
            )

        submitted = st.form_submit_button(
            "Predict House Price",
            type="primary",
            width="stretch",
        )

    if submitted:
        user_input = {
            "GrLivArea": gr_liv_area,
            "LotArea": lot_area,
            "TotalBsmtSF": total_bsmt_sf,
            "BedroomAbvGr": bedrooms,
            "FullBath": bathrooms,
            "OverallQual": overall_qual,
            "YearBuilt": year_built,
            "GarageCars": garage_cars,
            "Neighborhood": neighborhood,
            "GarageType": garage_type,
            "CentralAir": central_air,
        }

        # Convert the single input row into the exact 39 numerical columns expected by the model
        model_ready_input = prepare_single_input(user_input, feature_columns)
        predicted_price = float(model.predict(model_ready_input)[0])
        difference_vs_median = predicted_price - median_price

        sign = "+" if difference_vs_median >= 0 else "-"

        st.divider()
        st.subheader("Prediction Result")
        st.metric(
            label="Estimated House Sale Price",
            value=f"${predicted_price:,.0f}",
            delta=f"{sign}${abs(difference_vs_median):,.0f} vs dataset median (${median_price:,.0f})",
        )

    with st.expander("View Model Comparison Metrics (Test Set)"):
        metrics_df = pd.DataFrame(artifact["metrics"])
        st.dataframe(metrics_df, width="stretch", hide_index=True)
        st.caption(
            f"Best model selected based on lowest test error (MAE/RMSE) and highest R² score: "
            f"**{artifact['model_name']}**."
        )


if __name__ == "__main__":
    main()
