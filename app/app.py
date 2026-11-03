
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Real Estate Investment Advisor",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 Real Estate Investment Advisor")
st.markdown(
    "An intelligent platform for property investment analysis "
    "and five-year property value estimation."
)

# ==================================================
# 2. PROJECT PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data" / "process" / "cleaned_housing.csv"
)

MODEL_PATH = (
    BASE_DIR / "models" / "good_investment_model.pkl"
)

# ==================================================
# 3. LOAD DATASET
# ==================================================

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


try:
    df = load_data()

except FileNotFoundError:
    st.error(
        f"Dataset not found!\n\nExpected location:\n{DATA_PATH}"
    )
    st.stop()

except Exception as e:
    st.error(f"Error loading dataset: {e}")
    st.stop()


# ==================================================
# 4. LOAD TRAINED CLASSIFICATION MODEL
# ==================================================

@st.cache_resource
def load_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)

    return None


try:
    model = load_model()

except Exception as e:
    st.error(f"Error loading classification model: {e}")
    model = None


# ==================================================
# 5. FEATURE ENGINEERING
# ==================================================

# Create Amenity_Count if it does not exist

if "Amenity_Count" not in df.columns:

    if "Amenities" in df.columns:
        df["Amenity_Count"] = (
            df["Amenities"]
            .fillna("")
            .apply(
                lambda x: len([
                    a for a in str(x).split(",")
                    if a.strip()
                ])
            )
        )
    else:
        df["Amenity_Count"] = 0


# Create Transport_Category if it does not exist

if "Transport_Category" not in df.columns:

    if "Public_Transport_Accessibility" in df.columns:
        df["Transport_Category"] = (
            df["Public_Transport_Accessibility"]
        )


# ==================================================
# 6. CHECK REQUIRED DATASET COLUMNS
# ==================================================

required_columns = [
    "State",
    "City",
    "Locality",
    "Property_Type",
    "BHK",
    "Size_in_SqFt",
    "Price_in_Lakhs",
    "Age_of_Property",
    "Furnished_Status",
    "Parking_Space",
    "Security",
    "Public_Transport_Accessibility"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    st.error(
        "The dataset is missing these required columns: "
        + ", ".join(missing_columns)
    )
    st.stop()


# ==================================================
# 7. SIDEBAR FILTERS
# ==================================================

st.sidebar.header("🔎 Property Filters")

# State filter

states = ["All"] + sorted(
    df["State"].dropna().astype(str).unique().tolist()
)

selected_state = st.sidebar.selectbox(
    "Select State",
    states
)

filtered_df = df.copy()

if selected_state != "All":
    filtered_df = filtered_df[
        filtered_df["State"].astype(str) == selected_state
    ]


# City filter

cities = ["All"] + sorted(
    filtered_df["City"].dropna().astype(str).unique().tolist()
)

selected_city = st.sidebar.selectbox(
    "Select City",
    cities
)

if selected_city != "All":
    filtered_df = filtered_df[
        filtered_df["City"].astype(str) == selected_city
    ]


# Locality filter

localities = ["All"] + sorted(
    filtered_df["Locality"].dropna().astype(str).unique().tolist()
)

selected_locality = st.sidebar.selectbox(
    "Select Locality",
    localities
)

if selected_locality != "All":
    filtered_df = filtered_df[
        filtered_df["Locality"].astype(str) == selected_locality
    ]


# Property type filter

property_types = ["All"] + sorted(
    filtered_df["Property_Type"].dropna().astype(str).unique().tolist()
)

selected_type = st.sidebar.selectbox(
    "Property Type",
    property_types
)

if selected_type != "All":
    filtered_df = filtered_df[
        filtered_df["Property_Type"].astype(str) == selected_type
    ]


# Price filter

min_price = float(df["Price_in_Lakhs"].min())
max_price = float(df["Price_in_Lakhs"].max())

price_range = st.sidebar.slider(
    "Price Range (Lakhs)",
    min_value=min_price,
    max_value=max_price,
    value=(min_price, max_price)
)

filtered_df = filtered_df[
    filtered_df["Price_in_Lakhs"].between(
        price_range[0],
        price_range[1]
    )
]


# BHK filter

min_bhk = int(df["BHK"].min())
max_bhk = int(df["BHK"].max())

bhk_range = st.sidebar.slider(
    "BHK Range",
    min_value=min_bhk,
    max_value=max_bhk,
    value=(min_bhk, max_bhk)
)

filtered_df = filtered_df[
    filtered_df["BHK"].between(
        bhk_range[0],
        bhk_range[1]
    )
]


# ==================================================
# 8. DASHBOARD OVERVIEW
# ==================================================

st.subheader("📊 Real Estate Market Overview")

if filtered_df.empty:
    st.warning("No properties found for the selected filters.")
    st.stop()

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Properties",
    f"{len(filtered_df):,}"
)

col2.metric(
    "Average Property Price",
    f"₹{filtered_df['Price_in_Lakhs'].mean():.2f} L"
)

col3.metric(
    "Average Property Size",
    f"{filtered_df['Size_in_SqFt'].mean():.0f} Sq.Ft"
)

col4.metric(
    "Average BHK",
    f"{filtered_df['BHK'].mean():.1f}"
)

st.divider()


# ==================================================
# 9. SELECT PROPERTY
# ==================================================

st.subheader("🏡 Property Selection")

selected_index = st.selectbox(
    "Choose a property",
    filtered_df.index.tolist(),
    format_func=lambda i: (
        f"{filtered_df.loc[i, 'Locality']}, "
        f"{filtered_df.loc[i, 'City']} | "
        f"{filtered_df.loc[i, 'BHK']} BHK | "
        f"₹{filtered_df.loc[i, 'Price_in_Lakhs']} Lakhs"
    )
)

property_data = filtered_df.loc[selected_index]


# Display property details

col1, col2 = st.columns(2)

with col1:

    st.markdown("### Property Details")

    st.write("**State:**", property_data["State"])
    st.write("**City:**", property_data["City"])
    st.write("**Locality:**", property_data["Locality"])
    st.write("**Property Type:**", property_data["Property_Type"])
    st.write("**BHK:**", property_data["BHK"])
    st.write("**Size:**", property_data["Size_in_SqFt"], "Sq.Ft")
    st.write("**Price:** ₹", property_data["Price_in_Lakhs"], "Lakhs")

with col2:

    st.markdown("### Property Features")

    st.write("**Age:**", property_data["Age_of_Property"], "Years")
    st.write("**Furnishing:**", property_data["Furnished_Status"])
    st.write("**Parking:**", property_data["Parking_Space"])
    st.write("**Security:**", property_data["Security"])

    st.write(
        "**Transport:**",
        property_data["Public_Transport_Accessibility"]
    )

    st.write("**Amenities:**", property_data["Amenity_Count"])


st.divider()


# ==================================================
# 10. GOOD INVESTMENT CLASSIFICATION
# ==================================================

st.subheader("🤖 Good Investment Prediction")

if model is not None:

    feature_columns = [
        "State",
        "City",
        "Locality",
        "Property_Type",
        "Furnished_Status",
        "Parking_Space",
        "Security",
        "Facing",
        "Owner_Type",
        "Availability_Status",
        "Transport_Category",
        "BHK",
        "Size_in_SqFt",
        "Age_of_Property",
        "Floor_No",
        "Total_Floors",
        "Nearby_Schools",
        "Nearby_Hospitals",
        "Amenity_Count"
    ]

    missing_features = [
        col for col in feature_columns
        if col not in df.columns
    ]

    if missing_features:

        st.error(
            "Missing model input columns: "
            + ", ".join(missing_features)
        )

    else:

        input_data = pd.DataFrame(
            [property_data[feature_columns].to_dict()]
        )

        try:

            prediction = model.predict(input_data)[0]

            if prediction == 1:

                st.success(
                    "✅ This property is classified as a GOOD INVESTMENT."
                )

            else:

                st.warning(
                    "⚠️ This property is classified as NOT A GOOD INVESTMENT."
                )

            # Confidence score

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(input_data)[0]

                class_labels = list(model.classes_)
                predicted_position = class_labels.index(prediction)

                confidence = probabilities[predicted_position]

                st.metric(
                    "Prediction Confidence",
                    f"{confidence * 100:.2f}%"
                )

                st.caption(
                    "This is the model's predicted class probability, "
                    "not a guarantee of investment profitability."
                )

        except Exception as e:

            st.error(
                "Prediction failed. Check whether the model's "
                "training features and app input features match."
            )

            st.exception(e)

else:

    st.info(
        "Classification model not found. "
        "Train and save the model from notebook "
        "06_Classification_Experiment.ipynb."
    )

    st.code(
        "models/good_investment_model.pkl"
    )


st.divider()


# ==================================================
# 11. FUTURE PROPERTY VALUE ESTIMATION
# ==================================================

st.subheader("📈 Estimated Property Price After 5 Years")

st.write(
    "Calculate the future property price using the "
    "annual appreciation rate."
)

current_price = float(property_data["Price_in_Lakhs"])

growth_rate = st.slider(
    "Annual Appreciation Rate (%)",
    min_value=5,
    max_value=8,
    value=8
)

years = 5

future_price = current_price * (
    1 + growth_rate / 100
) ** years

col1, col2 = st.columns(2)

col1.metric(
    "Current Property Price",
    f"₹{current_price:.2f} Lakhs"
)

col2.metric(
    "Estimated Price After 5 Years",
    f"₹{future_price:.2f} Lakhs",
    delta=f"₹{future_price - current_price:.2f} Lakhs"
)


# Growth scenario comparison

rates = [5, 6, 7, 8]

scenario_df = pd.DataFrame({
    "Annual Growth Rate": [
        f"{rate}%" for rate in rates
    ],
    "Estimated Future Price": [
        current_price * (1 + rate / 100) ** years
        for rate in rates
    ]
})

st.markdown("### Future Price Scenarios")

st.dataframe(
    scenario_df.style.format({
        "Estimated Future Price": "₹{:.2f} Lakhs"
    }),
    use_container_width=True
)


# Future price chart

fig, ax = plt.subplots(figsize=(9, 4))

sns.barplot(
    data=scenario_df,
    x="Annual Growth Rate",
    y="Estimated Future Price",
    ax=ax
)

ax.set_title("Five-Year Property Value Estimation")
ax.set_xlabel("Annual Growth Rate")
ax.set_ylabel("Estimated Price (Lakhs)")

st.pyplot(fig)

plt.close(fig)

st.caption(
    "This is an assumption-based scenario estimate, "
    "not a trained regression model prediction."
)


st.divider()


# ==================================================
# 12. VISUAL INSIGHTS
# ==================================================

st.subheader("📊 Real Estate Visual Insights")

tab1, tab2, tab3 = st.tabs([
    "City Analysis",
    "Price Analysis",
    "Property Analysis"
])


# City analysis

with tab1:

    city_prices = (
        filtered_df.groupby("City")["Price_in_Lakhs"]
        .mean()
        .sort_values(ascending=False)
        .head(10)
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    city_prices.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title("Top 10 Cities by Average Property Price")
    ax.set_ylabel("Average Price (Lakhs)")
    ax.set_xlabel("City")

    plt.xticks(rotation=45)

    st.pyplot(fig)

    plt.close(fig)


# Price analysis

with tab2:

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.scatterplot(
        data=filtered_df,
        x="Size_in_SqFt",
        y="Price_in_Lakhs",
        hue="Property_Type",
        alpha=0.6,
        ax=ax
    )

    ax.set_title("Property Size vs Property Price")
    ax.set_xlabel("Size (Sq.Ft)")
    ax.set_ylabel("Price (Lakhs)")

    st.pyplot(fig)

    plt.close(fig)


# Property analysis

with tab3:

    property_prices = (
        filtered_df.groupby("Property_Type")["Price_in_Lakhs"]
        .mean()
        .sort_values(ascending=False)
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    property_prices.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title("Average Price by Property Type")
    ax.set_ylabel("Average Price (Lakhs)")

    plt.xticks(rotation=30)

    st.pyplot(fig)

    plt.close(fig)


st.divider()


# ==================================================
# 13. FEATURE IMPORTANCE
# ==================================================

st.subheader("⭐ Model Feature Importance")

if model is not None:

    try:

        if hasattr(model, "named_steps"):

            estimator = list(model.named_steps.values())[-1]

            preprocessor = list(
                model.named_steps.values()
            )[-2]

            if hasattr(estimator, "feature_importances_"):

                importance = estimator.feature_importances_

                feature_names = (
                    preprocessor.get_feature_names_out()
                )

                importance_df = pd.DataFrame({
                    "Feature": feature_names,
                    "Importance": importance
                })

                importance_df = (
                    importance_df
                    .sort_values(
                        by="Importance",
                        ascending=False
                    )
                    .head(15)
                )

                fig, ax = plt.subplots(figsize=(10, 6))

                sns.barplot(
                    data=importance_df,
                    x="Importance",
                    y="Feature",
                    ax=ax
                )

                ax.set_title("Top 15 Important Features")

                st.pyplot(fig)

                plt.close(fig)

            else:

                st.info(
                    "The selected classifier does not provide "
                    "built-in feature importance."
                )

        else:

            st.info(
                "Save the preprocessing and classification "
                "steps together as one pipeline to display "
                "feature importance."
            )

    except Exception as e:

        st.warning(
            f"Could not display feature importance: {e}"
        )

else:

    st.info(
        "Feature importance will appear after the "
        "classification model is trained and saved."
    )


# ==================================================
# 14. FILTERED PROPERTY DATA
# ==================================================

st.divider()

st.subheader("🏘️ Available Properties")

display_columns = [
    "State",
    "City",
    "Locality",
    "Property_Type",
    "BHK",
    "Size_in_SqFt",
    "Price_in_Lakhs",
    "Price_per_SqFt"
]

display_columns = [
    col for col in display_columns
    if col in filtered_df.columns
]

st.dataframe(
    filtered_df[display_columns].reset_index(drop=True),
    use_container_width=True
)


# ==================================================
# 15. FOOTER
# ==================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center">
        <p><b>Real Estate Investment Advisor</b></p>
        <p>Python | Machine Learning | Data Analytics | Streamlit</p>
        <p>Investment predictions and future values are estimates,
        not guaranteed financial returns.</p>
    </div>
    """,
    unsafe_allow_html=True
)
