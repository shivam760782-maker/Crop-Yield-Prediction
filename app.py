
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Crop Yield Prediction",
    page_icon="🌾",
    layout="wide"
)

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("crop_yield_model.pkl")

model = load_model()

# Custom CSS
st.markdown("""
<style>
.main {
    background-color: #f5f9f4;
}
h1 {
    color: #237a3b;
    text-align: center;
}
.subtitle {
    text-align: center;
    color: gray;
    font-size: 18px;
}
.stButton>button {
    background-color: #238b45;
    color: white;
    width: 100%;
    border-radius: 8px;
    height: 45px;
}
</style>
""", unsafe_allow_html=True)

# Header
st.title("🌾 Crop Yield Prediction System")

st.markdown(
    '<p class="subtitle">Machine Learning Based Agricultural Yield Prediction</p>',
    unsafe_allow_html=True
)

st.divider()

st.subheader("Enter Agricultural Information")

# Input form
with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        crop = st.selectbox(
            "Select Crop",
            [
                "Rice", "Wheat", "Maize",
                "Cotton", "Sugarcane",
                "Groundnut", "Potato",
                "Pulses", "Millets"
            ]
        )

        state = st.selectbox(
            "Select State",
            [
                "Uttar Pradesh",
                "Punjab",
                "Haryana",
                "Maharashtra",
                "Bihar",
                "Madhya Pradesh",
                "Rajasthan",
                "West Bengal",
                "Gujarat",
                "Karnataka",
                "Tamil Nadu",
                "Andhra Pradesh"
            ]
        )

        year = st.number_input(
            "Crop Year",
            min_value=1997,
            max_value=2020,
            value=2020
        )

        season = st.selectbox(
            "Select Season",
            [
                "Kharif",
                "Rabi",
                "Summer",
                "Whole Year",
                "Winter",
                "Autumn"
            ]
        )

    with col2:
        area = st.number_input(
            "Cultivation Area",
            min_value=0.01,
            value=1000.0
        )

        rainfall = st.number_input(
            "Annual Rainfall",
            min_value=0.0,
            value=1000.0
        )

        fertilizer = st.number_input(
            "Fertilizer Usage",
            min_value=0.0,
            value=50000.0
        )

        pesticide = st.number_input(
            "Pesticide Usage",
            min_value=0.0,
            value=500.0
        )

    submit = st.form_submit_button(
        "Predict Crop Yield 🌱"
    )

# Prediction
if submit:

    input_data = pd.DataFrame({
        "Crop": [crop],
        "Crop_Year": [year],
        "Season": [season],
        "State": [state],
        "Area": [area],
        "Annual_Rainfall": [rainfall],
        "Fertilizer": [fertilizer],
        "Pesticide": [pesticide]
    })

    prediction = model.predict(input_data)[0]

    st.divider()

    st.subheader("Prediction Result")

    if prediction < 0:
        st.warning(
            "The model produced a negative yield prediction. "
            "Please check the input values and model limitations."
        )
    else:
        st.success("Crop yield prediction completed!")

        st.metric(
            label="Predicted Crop Yield",
            value=f"{prediction:.2f}"
        )

        st.info(
            "This prediction is an estimate based on historical "
            "agricultural data. It is not a guaranteed actual yield."
        )

st.divider()

st.caption(
    "Crop Yield Prediction System | Machine Learning Project"
)
