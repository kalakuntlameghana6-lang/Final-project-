from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "no_show_pipeline.joblib"

st.set_page_config(page_title="Appointment No-Show Predictor", page_icon="🏥", layout="centered")
st.title("🏥 Healthcare Appointment No-Show Prediction")
st.write("Enter appointment details to estimate the chance of a missed appointment.")

if not MODEL_PATH.exists():
    st.warning("Model file not found. First run: `python train_model.py`")
    st.stop()

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

with st.form("prediction_form"):
    age = st.slider("Patient age", 18, 100, 35)
    weekday = st.selectbox(
        "Appointment weekday",
        ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
    )
    sms = st.selectbox("SMS reminder received?", ["Yes", "No"])
    lead_days = st.number_input(
        "Days between scheduling and appointment", min_value=0, max_value=365, value=7
    )
    previous = st.number_input("Previous no-shows", min_value=0, max_value=20, value=0)
    scholarship = st.selectbox("Scholarship status", ["No", "Yes"])
    submitted = st.form_submit_button("Predict no-show risk")

if submitted:
    sample = pd.DataFrame([{
        "age": age,
        "weekday": weekday,
        "sms_received": sms,
        "days_between_scheduling_and_appointment": lead_days,
        "previous_no_shows": previous,
        "scholarship": scholarship
    }])
    probability = float(model.predict_proba(sample)[0, 1])
    prediction = int(probability >= 0.5)
    st.metric("Estimated no-show probability", f"{probability:.1%}")
    if prediction:
        st.warning("Model result: Higher estimated no-show risk")
    else:
        st.success("Model result: Lower estimated no-show risk")
    st.caption("This is an educational estimate from synthetic data, not a clinical or operational decision.")
