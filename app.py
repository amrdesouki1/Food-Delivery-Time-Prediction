
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

#Page Title
st.set_page_config(
    page_title="Food Delivery Prediction",
    page_icon="🍔",
    layout="wide"
)

#loud data

@st.cache_data
def load_data():
    df = pd.read_csv("Food_Delivery_Time_Prediction.csv")

    df["Order_Date"] = pd.to_datetime(
        df["Order_Date"],
        dayfirst=True
    )

    df["Year"] = df["Order_Date"].dt.year
    df["Month"] = df["Order_Date"].dt.month
    df["Day"] = df["Order_Date"].dt.day

    # Keep only logical delivery times
    df = df[
        df["Time_taken_min"] > df["Preparation_Time_Min"]
    ]

    return df


df = load_data()

# Train model

@st.cache_resource
def train_model(data):

    features = [
        "Preparation_Time_Min",
        "Road_Distance_km",
        "Average_Speed_kmph",
        "Traffic_Level",
        "Delivery_Distance_Category",
        "Vehicle_Type",
        "Weather",
        "Pickup_Zone"
    ]

    X = data[features]
    y = data["Time_taken_min"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    ordinal_cols = [
        "Traffic_Level",
        "Delivery_Distance_Category"
    ]

    onehot_cols = [
        "Vehicle_Type",
        "Weather",
        "Pickup_Zone"
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "ordinal",
                OrdinalEncoder(
                    categories=[
                        ["Low", "Moderate", "High", "Severe"],
                        ["Short", "Medium", "Long"]
                    ]
                ),
                ordinal_cols
            ),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore"),
                onehot_cols
            )
        ],
        remainder="passthrough"
    )

    X_train_encoded = preprocessor.fit_transform(X_train)
    X_test_encoded = preprocessor.transform(X_test)

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=5,
        random_state=42
    )

    model.fit(X_train_encoded, y_train)

    y_pred = model.predict(X_test_encoded)

    r2 = r2_score(y_test, y_pred)

    return model, preprocessor, r2


model, preprocessor, model_r2 = train_model(df)

# sidebar
st.sidebar.title("🍔 Food Delivery")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate",
    [
        "🏠 Overview",
        "📊 Data Insights",
        "🤖 Prediction"
    ]
)

# overview page
if page == "🏠 Overview":

    st.title("🍔 Food Delivery Time Prediction")

    st.markdown(
        """
        ### Predicting delivery time using machine learning

        This application analyzes food delivery data and uses a
        **Random Forest Regression model** to predict the expected
        delivery time for new orders.
        """
    )

    st.markdown("---")

    # KPIs
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "📦 Total Orders",
            f"{len(df):,}"
        )

    with col2:
        st.metric(
            "⏱️ Avg Delivery Time",
            f"{df['Time_taken_min'].mean():.1f} min"
        )

    with col3:
        st.metric(
            "🛣️ Avg Distance",
            f"{df['Road_Distance_km'].mean():.1f} km"
        )

    with col4:
        st.metric(
            "🚗 Avg Speed",
            f"{df['Average_Speed_kmph'].mean():.1f} km/h"
        )

    st.markdown("---")

    col1, col2 = st.columns(2)

    # Traffic chart
    with col1:

        traffic_avg = (
            df.groupby("Traffic_Level")["Time_taken_min"]
            .mean()
            .reindex(
                ["Low", "Moderate", "High", "Severe"]
            )
        )

        fig, ax = plt.subplots(figsize=(8, 5))

        ax.barh(
            traffic_avg.index,
            traffic_avg.values
        )

        ax.set_title(
            "Average Delivery Time by Traffic Level"
        )

        ax.set_xlabel("Average Delivery Time (min)")

        st.pyplot(fig)

    # Hourly chart
    with col2:

        hourly_avg = (
            df.groupby("Order_Hour")["Time_taken_min"]
            .mean()
        )

        fig, ax = plt.subplots(figsize=(8, 5))

        ax.plot(
            hourly_avg.index,
            hourly_avg.values,
            marker="o"
        )

        ax.set_title(
            "Average Delivery Time by Order Hour"
        )

        ax.set_xlabel("Order Hour")
        ax.set_ylabel("Average Delivery Time (min)")

        st.pyplot(fig)



# data insights page
elif page == "📊 Data Insights":

    st.title("📊 Data Insights")

    st.markdown(
        "Explore the main patterns and relationships in the dataset."
    )

    # -----------------------------------------------------
    # Dataset preview
    # -----------------------------------------------------

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(5),
        use_container_width=True
    )

    st.markdown("---")

    # -----------------------------------------------------
    # Distribution
    # -----------------------------------------------------

    st.subheader("📈 Numerical Features Distribution")

    numerical_cols = df.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    binary_cols = [
        col for col in numerical_cols
        if df[col].nunique() == 2
    ]

    numerical_cols = [
        col for col in numerical_cols
        if col not in binary_cols
    ]

    df[numerical_cols].hist(
        bins=30,
        figsize=(16, 12),)

    fig = plt.gcf()
    fig.set_size_inches(16, 12)

    st.pyplot(fig)

    st.markdown("---")


    # -----------------------------------------------------
    # Correlation
    # -----------------------------------------------------

    st.subheader("🔥 Correlation Heatmap")

    corr = df.corr(
        numeric_only=True
    )

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        ax=ax
    )

    st.pyplot(fig)

    st.markdown("---")

    # -----------------------------------------------------
    # Traffic Analysis
    # -----------------------------------------------------

    st.subheader(
        "🚦 Delivery Time by Traffic Level"
    )

    traffic_avg = (
        df.groupby("Traffic_Level")["Time_taken_min"]
        .mean()
        .reindex(
            ["Low", "Moderate", "High", "Severe"]
        )
    )

    st.bar_chart(traffic_avg)



# PREDICTION
# =========================================================

elif page == "🤖 Prediction":

    st.title("🤖 Delivery Time Prediction")

    st.markdown(
        """
        Enter the details of a delivery order below,
        and the machine learning model will estimate
        the delivery time.
        """
    )

    st.markdown("---")

    col1, col2 = st.columns(2)

    # -----------------------------------------------------
    # Numerical Inputs
    # -----------------------------------------------------

    with col1:

        preparation_time = st.number_input(
            "Preparation Time (min)",
            min_value=1.0,
            max_value=120.0,
            value=15.0
        )

        road_distance = st.number_input(
            "Road Distance (km)",
            min_value=0.1,
            max_value=100.0,
            value=5.0
        )

        average_speed = st.number_input(
            "Average Speed (km/h)",
            min_value=1.0,
            max_value=100.0,
            value=30.0
        )

        traffic_level = st.selectbox(
            "Traffic Level",
            [
                "Low",
                "Moderate",
                "High",
                "Severe"
            ]
        )

    # -----------------------------------------------------
    # Categorical Inputs
    # -----------------------------------------------------

    with col2:

        distance_category = st.selectbox(
            "Delivery Distance Category",
            [
                "Short",
                "Medium",
                "Long"
            ]
        )

        vehicle_type = st.selectbox(
            "Vehicle Type",
            sorted(
                df["Vehicle_Type"]
                .dropna()
                .unique()
                .tolist()
            )
        )

        weather = st.selectbox(
            "Weather",
            sorted(
                df["Weather"]
                .dropna()
                .unique()
                .tolist()
            )
        )

        pickup_zone = st.selectbox(
            "Pickup Zone",
            sorted(
                df["Pickup_Zone"]
                .dropna()
                .unique()
                .tolist()
            )
        )

    st.markdown("---")

    # -----------------------------------------------------
    # Prediction Button
    # -----------------------------------------------------

    if st.button(
        "🚀 Predict Delivery Time",
        use_container_width=True
    ):

        input_data = pd.DataFrame({
            "Preparation_Time_Min": [
                preparation_time
            ],
            "Road_Distance_km": [
                road_distance
            ],
            "Average_Speed_kmph": [
                average_speed
            ],
            "Traffic_Level": [
                traffic_level
            ],
            "Delivery_Distance_Category": [
                distance_category
            ],
            "Vehicle_Type": [
                vehicle_type
            ],
            "Weather": [
                weather
            ],
            "Pickup_Zone": [
                pickup_zone
            ]
        })

        input_encoded = preprocessor.transform(
            input_data
        )

        prediction = model.predict(
            input_encoded
        )[0]

        st.success(
            f"⏱️ Estimated Delivery Time: "
            f"{prediction:.1f} minutes"
        )

        st.info(
            f"Model R² Score: {model_r2:.2f}"
        )