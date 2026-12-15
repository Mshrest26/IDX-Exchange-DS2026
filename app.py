
import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(
    page_title="HomeValue",
    layout="wide")

st.title("Home Value")

st.subheader("Find Your Property's True Value.")

st.write(
    "Smart property price estimation.")

st.divider()

@st.cache_resource
def load_artifacts():

    model = joblib.load("lightgbm_model.joblib")
    geo_encoder = joblib.load("geographic_encoding.joblib")
    feature_config = joblib.load("model_features_B.joblib")
    model_feature_columns = feature_config["model_feature_columns"]
    ppsf_stats = None

    if "zipcode_median_ppsf" in model_feature_columns:
        ppsf_data = joblib.load("zipcode_ppsf_stats.joblib")
        ppsf_stats = ppsf_data["zip_medians"]

        if isinstance(ppsf_stats, pd.Series):
            ppsf_stats.index = (ppsf_stats.index.astype(str).str.strip())

        elif isinstance(ppsf_stats, dict):
            ppsf_stats = {
                str(k).strip(): v
                for k, v in ppsf_stats.items()}

    return model, geo_encoder, feature_config, ppsf_stats

try:
    model, geo_encoder, feature_config, ppsf_stats = load_artifacts()

except Exception as e:
    st.error(f"Unable to load model files: {e}")
    st.stop()

numeric_cols_B = feature_config["numeric_cols_B"]

bool_cols_B = feature_config["bool_cols_B"]

categorical_cols_B = feature_config["categorical_cols_B"]

model_feature_columns = feature_config["model_feature_columns"]

fitted_medians = geo_encoder["fitted_medians"]

global_median = geo_encoder["global_median"]

median_feature_map = geo_encoder["median_feature_map"]

model_categorical = getattr(model, "pandas_categorical", None)

if list(model.feature_name_) != model_feature_columns:
    st.error(
        "Model features do not match the saved feature configuration.")

    st.stop()

if (
    model_categorical is not None
    and len(model_categorical) != len(categorical_cols_B)):

    st.error(
        "Categorical feature definitions do not match the trained model.")

    st.stop()

st.header("Property Information")

st.write(
    "Enter the property details below to estimate its market value.")

with st.container(border=True):
    st.subheader("Property Characteristics")
    col1, col2 = st.columns(2)
    with col1:
        bedrooms = st.number_input(
            "Bedrooms",
            min_value=1,
            max_value=20,
            value=3,
            step=1,
            help="Number of bedrooms in the property.")

        bathrooms = st.number_input(
            "Bathrooms",
            min_value=1.0,
            max_value=20.0,
            value=2.0,
            step=0.5,
            help="Total number of bathrooms.")

    with col2:
        living_area = st.number_input(
            "Living Area (sq ft)",
            min_value=100,
            value=1800,
            step=100,
            help="Interior living space in square feet.")

        lot_size = st.number_input(
            "Lot Size (sq ft)",
            min_value=100,
            value=6000,
            step=100,
            help="Total land area in square feet.")


with st.container(border=True):
    st.subheader("📍 Property Location")
    col1, col2 = st.columns(2)
    with col1:
        city = st.text_input(
            "City",
            placeholder="e.g. Los Angeles").strip()

    with col2:
        zipcode = st.text_input(
            "Zipcode",
            placeholder="e.g. 90001",
            max_chars=10).strip()

def create_prediction_features(
    bedrooms,
    bathrooms,
    living_area,
    lot_size,
    city,
    zipcode):

    city_clean = str(city).strip()
    zipcode_clean = str(zipcode).strip()

    input_data = pd.DataFrame([{
        "BedroomsTotal": bedrooms,
        "BathroomsTotalInteger": bathrooms,
        "LivingArea": living_area,
        "LotSizeSquareFeet": lot_size,
        "City": city_clean,
        "PostalCode": zipcode_clean}])

    input_data["Bed_Bath_Ratio"] = bedrooms / bathrooms

    input_data["LogLivingArea"] = np.log(living_area)

    for source_col, feature_col in median_feature_map.items():
        lookup = fitted_medians[source_col]

        if source_col == "City":
            lookup_value = city_clean

        elif source_col == "PostalCode":
            lookup_value = zipcode_clean

        else:
            continue

        normalized_lookup = {
            str(k).strip(): v
            for k, v in lookup.items()}

        value = normalized_lookup.get(lookup_value, global_median)

        input_data[feature_col] = value

    if "zipcode_median_ppsf" in model_feature_columns:
        if ppsf_stats is None:
            raise ValueError(
                "Zipcode PPSF lookup was not loaded.")

        zipcode_value = ppsf_stats.get(zipcode_clean, np.nan)

        if pd.isna(zipcode_value):
            raise ValueError(
                f"No PPSF statistics available for zipcode "
                f"{zipcode_clean}. Please use a zipcode "
                "available in the training lookup.")

        input_data["zipcode_median_ppsf"] = zipcode_value

    missing_features = [
        col for col in model_feature_columns
        if col not in input_data.columns]

    if missing_features:
        raise ValueError(
            f"Missing model features: {missing_features}")

    input_data = input_data.reindex(columns=model_feature_columns)

    for col in numeric_cols_B:
        if col in input_data.columns:
            input_data[col] = pd.to_numeric(input_data[col], errors="coerce")

    for col in bool_cols_B:
        if col in input_data.columns:
            input_data[col] = input_data[col].astype(bool)

    if model_categorical is not None:
        for col, categories in zip(categorical_cols_B, model_categorical):

            if col in input_data.columns:
                input_data[col] = pd.Categorical(input_data[col], categories=categories)

    else:
        for col in categorical_cols_B:
            if col in input_data.columns:
                input_data[col] = input_data[col].astype("category")

    if list(input_data.columns) != model_feature_columns:
        raise ValueError(
            "Prediction feature order does not match training.")

    if input_data.isnull().any().any():
        null_columns = input_data.columns[input_data.isnull().any()].tolist()

        raise ValueError(
            f"Missing values in prediction features: {null_columns}")

    return input_data

st.divider()

predict_button = st.button(
    "✨ Estimate Property Value",
    type="primary",
    use_container_width=True)

if predict_button:
    if not city or not zipcode:
        st.warning(
            "Please enter both the city and zipcode.")

    else:
        try:
            with st.spinner("Analyzing property details..."):

                input_data = create_prediction_features(
                    bedrooms=bedrooms,
                    bathrooms=bathrooms,
                    living_area=living_area,
                    lot_size=lot_size,
                    city=city,
                    zipcode=zipcode)

                prediction = model.predict(input_data)[0]

            if not np.isfinite(prediction):
                raise ValueError(
                    "The model returned an invalid prediction.")

            st.divider()

            st.header("Your Estimated Market Value")

            st.metric(
                label="Estimated Property Value",
                value=f"${prediction:,.0f}")

            st.caption(
                "Machine learning based property valuation")

            st.success(
                "Property valuation completed successfully!")

            st.subheader("Property Summary")

            metric1, metric2, metric3, metric4 = st.columns(4)

            metric1.metric("Bedrooms", bedrooms)

            metric2.metric("Bathrooms", bathrooms)

            metric3.metric(
                "Living Area",
                f"{living_area:,} sq ft")

            metric4.metric(
                "Lot Size",
                f"{lot_size:,} sq ft")

            st.caption(
                f"Location: {city}, {zipcode}")

        except Exception as e:
            st.error(
                f"Prediction error: {e}")

st.divider()

st.subheader("HomeValue | Housing Price Predictor")

st.caption(
    "Property estimates are for informational purposes only "
    "and are not professional appraisals.")
