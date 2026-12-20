import json
import logging
import time
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("delivery-deploy")

PIPELINE_PATH = Path(__file__).resolve().parent.parent / "model" / "delivery_time_pipeline.joblib"

TRAFFIC_LEVELS = ["Low", "Moderate", "High", "Severe"]
VEHICLE_TYPES = ["Bicycle", "Bike", "Electric Scooter", "Scooter"]
PICKUP_ZONES = ["CBD", "Commercial", "Industrial", "Residential", "Suburban"]

EXAMPLES = [
    {"prep": 15.0, "dist": 6.5, "traffic": "Moderate", "vehicle": "Bike", "zone": "CBD"},
    {"prep": 25.0, "dist": 12.0, "traffic": "High", "vehicle": "Scooter", "zone": "Commercial"},
    {"prep": 10.0, "dist": 3.0, "traffic": "Low", "vehicle": "Electric Scooter", "zone": "Residential"},
]

st.set_page_config(page_title="Food Delivery Time Prediction", page_icon="🛵")


@st.cache_resource
def load_pipeline():
    return joblib.load(PIPELINE_PATH)


pipeline = load_pipeline()

# Default values (same as the Gradio version)
defaults = {
    "prep": 15.0,
    "dist": 6.5,
    "traffic": "Moderate",
    "vehicle": "Bike",
    "zone": "CBD",
}
for key, value in defaults.items():
    st.session_state.setdefault(key, value)


def load_example(example):
    for key, value in example.items():
        st.session_state[key] = value


st.title("🛵 Food Delivery Time Prediction")
st.markdown("أدخل بيانات الطلب الحالية (بدون `Average_Speed_kmph`) لحساب زمن التوصيل المتوقع.")

col1, col2, col3 = st.columns(3)
with col1:
    prep_time = st.number_input("Preparation_Time_Min", min_value=0.0, step=1.0, key="prep")
with col2:
    distance = st.number_input("Road_Distance_km", min_value=0.1, step=0.5, key="dist")
with col3:
    traffic = st.selectbox("Traffic_Level", TRAFFIC_LEVELS, key="traffic")

col4, col5 = st.columns(2)
with col4:
    vehicle = st.selectbox("Vehicle_Type", VEHICLE_TYPES, key="vehicle")
with col5:
    zone = st.selectbox("Pickup_Zone", PICKUP_ZONES, key="zone")

st.caption("Examples")
ex_cols = st.columns(len(EXAMPLES))
for i, example in enumerate(EXAMPLES):
    label = f"{example['vehicle']} / {example['zone']} / {example['traffic']}"
    ex_cols[i].button(label, key=f"ex_{i}", on_click=load_example, args=(example,))

if st.button("Predict Delivery Time", type="primary"):
    start = time.perf_counter()

    if prep_time is None or prep_time < 0:
        st.error("Preparation_Time_Min لازم يكون رقم أكبر من أو يساوي 0.")
    elif distance is None or distance <= 0:
        st.error("Road_Distance_km لازم يكون أكبر من 0.")
    else:
        input_df = pd.DataFrame([
            {
                "Preparation_Time_Min": float(prep_time),
                "Road_Distance_km": float(distance),
                "Traffic_Level": traffic,
                "Vehicle_Type": vehicle,
                "Pickup_Zone": zone,
            }
        ])

        pred = float(pipeline.predict(input_df)[0])
        latency_ms = (time.perf_counter() - start) * 1000

        logger.info(
            json.dumps({
                "pred_min": round(pred, 2),
                "latency_ms": round(latency_ms, 2),
                "traffic_level": traffic,
                "vehicle_type": vehicle,
                "pickup_zone": zone,
            })
        )

        r1, r2 = st.columns(2)
        r1.metric("Predicted Time_taken_min", f"{pred:.2f} دقيقة")
        r2.metric("Inference Latency", f"{latency_ms:.1f} ms")