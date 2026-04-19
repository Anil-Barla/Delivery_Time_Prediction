import streamlit as st
import pandas as pd
import pickle
from pathlib import Path

st.set_page_config(
    page_title="Food Delivery Time Predictor",
    page_icon="🚚",
    layout="wide"
)

# ----------------------------
# File paths
# ----------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_random_forest_model.pkl"
ENCODER_PATH = BASE_DIR / "all_label_encoders.pkl"

# ----------------------------
# Load model and encoders
# ----------------------------
@st.cache_resource
def load_artifacts():
    with open(MODEL_PATH, "rb") as model_file:
        model = pickle.load(model_file)

    with open(ENCODER_PATH, "rb") as encoder_file:
        label_encoders = pickle.load(encoder_file)

    return model, label_encoders


def encode_input(dataframe, label_encoders):
    encoded_df = dataframe.copy()

    for column, encoder in label_encoders.items():
        if column in encoded_df.columns:
            encoded_df[column] = encoder.transform(encoded_df[column])

    return encoded_df


def get_delivery_status(prediction):
    if prediction <= 30:
        return "⚡ Very Fast Delivery"
    elif prediction <= 45:
        return "✅ Fast Delivery"
    elif prediction <= 60:
        return "🕒 Moderate Delivery"
    else:
        return "🚦 Slower Delivery"


# ----------------------------
# Custom styling
# ----------------------------
st.markdown(
    """
    <style>
    .main-title {
        font-size: 36px;
        font-weight: 700;
        color: #1f2937;
        margin-bottom: 5px;
    }
    .sub-text {
        font-size: 16px;
        color: #4b5563;
        margin-bottom: 25px;
    }
    .prediction-box {
        background: linear-gradient(135deg, #f97316, #fb923c);
        padding: 28px;
        border-radius: 18px;
        color: white;
        text-align: center;
        box-shadow: 0 8px 20px rgba(0,0,0,0.12);
    }
    .prediction-time {
        font-size: 48px;
        font-weight: 800;
        margin: 5px 0;
    }
    .small-note {
        color: #6b7280;
        font-size: 14px;
        margin-top: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ----------------------------
# Header
# ----------------------------
st.markdown('<div class="main-title">🚚 Food Delivery Time Predictor</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-text">Predict the estimated delivery time in minutes using your trained Random Forest model.</div>',
    unsafe_allow_html=True
)

# ----------------------------
# Load assets safely
# ----------------------------
try:
    model, label_encoders = load_artifacts()
except FileNotFoundError as error:
    st.error(f"File not found: {error}")
    st.info("Make sure these files are in the same folder as main.py:\n- best_random_forest_model.pkl\n- all_label_encoders.pkl")
    st.stop()
except Exception as error:
    st.error(f"Error loading model files: {error}")
    st.stop()

# ----------------------------
# Sidebar info
# ----------------------------
st.sidebar.header("About this app")
st.sidebar.write("This UI uses your saved Random Forest model and label encoders.")
st.sidebar.write("Target prediction: **Delivery_Time_min**")

st.sidebar.header("Expected input features")
st.sidebar.write(
    """
    - Distance_km  
    - Weather  
    - Traffic_Level  
    - Time_of_Day  
    - Vehicle_Type  
    - Preparation_Time_min  
    - Courier_Experience_yrs
    """
)

# ----------------------------
# Input UI
# ----------------------------
col1, col2 = st.columns(2)

with col1:
    st.subheader("Order Details")
    distance_km = st.number_input(
        "Distance (km)",
        min_value=0.0,
        max_value=100.0,
        value=10.0,
        step=0.1
    )

    weather = st.selectbox(
        "Weather",
        options=list(label_encoders["Weather"].classes_)
    )

    traffic_level = st.selectbox(
        "Traffic Level",
        options=list(label_encoders["Traffic_Level"].classes_)
    )

    time_of_day = st.selectbox(
        "Time of Day",
        options=list(label_encoders["Time_of_Day"].classes_)
    )

with col2:
    st.subheader("Delivery Details")
    vehicle_type = st.selectbox(
        "Vehicle Type",
        options=list(label_encoders["Vehicle_Type"].classes_)
    )

    preparation_time_min = st.number_input(
        "Preparation Time (min)",
        min_value=0,
        max_value=180,
        value=20,
        step=1
    )

    courier_experience_yrs = st.number_input(
        "Courier Experience (years)",
        min_value=0.0,
        max_value=30.0,
        value=3.0,
        step=0.5
    )

# ----------------------------
# Prediction
# ----------------------------
st.write("")
predict_button = st.button("Predict Delivery Time", use_container_width=True)

if predict_button:
    try:
        input_df = pd.DataFrame([{
            "Distance_km": distance_km,
            "Weather": weather,
            "Traffic_Level": traffic_level,
            "Time_of_Day": time_of_day,
            "Vehicle_Type": vehicle_type,
            "Preparation_Time_min": preparation_time_min,
            "Courier_Experience_yrs": courier_experience_yrs
        }])

        encoded_input = encode_input(input_df, label_encoders)

        # Ensure column order matches training
        if hasattr(model, "feature_names_in_"):
            encoded_input = encoded_input[model.feature_names_in_]

        prediction = model.predict(encoded_input)[0]
        prediction = round(float(prediction), 2)

        status = get_delivery_status(prediction)

        st.markdown(
            f"""
            <div class="prediction-box">
                <div style="font-size:18px;">Estimated Delivery Time</div>
                <div class="prediction-time">{prediction} min</div>
                <div style="font-size:20px; font-weight:600;">{status}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        with st.expander("View input used for prediction"):
            st.dataframe(input_df, use_container_width=True)

        st.markdown(
            '<div class="small-note">Prediction is generated from your trained Random Forest model.</div>',
            unsafe_allow_html=True
        )

    except ValueError as error:
        st.error(f"Input encoding error: {error}")
        st.info("Please select only values supported by the label encoders.")
    except Exception as error:
        st.error(f"Prediction failed: {error}")

# ----------------------------
# Footer
# ----------------------------
st.write("---")
st.caption("Built with Streamlit using your pre-trained model and saved label encoders.")
