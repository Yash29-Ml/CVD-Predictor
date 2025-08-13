import pandas as pd
import numpy as np
import streamlit as st
import pickle
import os

FEATURES = ['male', 'age', 'currentSmoker', 'cigsPerDay',
            'BPMeds', 'prevalentStroke', 'prevalentHyp', 'diabetes',
            'totChol', 'sysBP', 'diaBP', 'BMI', 'heartRate']

def load_model_and_scaler():
    model_path = "cvd_model.pkl"
    scaler_path = "cvd_scaler.pkl"

    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        st.error(f"❌ Missing files! Expected:\n{model_path}\n{scaler_path}")
        st.stop()

    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    return model, scaler

def run_frontend(model, scaler):
    st.title("🫀 CVD Risk Predictor")
    st.write("Estimate a patient's 10-year risk of developing cardiovascular disease.")

    input_data = [
        1 if st.selectbox("Gender", ["Female", "Male"]) == "Male" else 0,
        st.slider("Age", 0, 80, 30),
        1 if st.selectbox("Smoker", ["No", "Yes"]) == "Yes" else 0,
        st.slider("Cigarettes per Day", 0, 60, 0),
        1 if st.selectbox("On BP Medication?", ["No", "Yes"]) == "Yes" else 0,
        1 if st.selectbox("History of Stroke?", ["No", "Yes"]) == "Yes" else 0,
        1 if st.selectbox("Hypertension?", ["No", "Yes"]) == "Yes" else 0,
        1 if st.selectbox("Diabetes?", ["No", "Yes"]) == "Yes" else 0,
        st.slider("Total Cholesterol", 100, 400, 180),
        st.slider("Systolic BP", 90, 200, 120),
        st.slider("Diastolic BP", 60, 120, 80),
        st.slider("BMI", 15.0, 45.0, 22.0),
        st.slider("Heart Rate", 40, 120, 70)
    ]

    if st.button("Predict CVD Risk"):
        new_point_df = pd.DataFrame([input_data], columns=FEATURES)

        try:
            new_point_scaled = scaler.transform(new_point_df)
            pred_class = model.predict(new_point_scaled)[0]
            pred_proba = model.predict_proba(new_point_scaled)[0][1]

            st.write(f"**Predicted Class:** {'Yes' if pred_class == 1 else 'No'}")
            st.write(f"**Probability of Developing CVD:** {pred_proba:.4f}")
            if pred_class == 1:
                st.warning("⚠️ High risk of developing cardiovascular disease.")
            else:
                st.success("✅ Low risk of developing cardiovascular disease.")

        except ValueError as e:
            st.error(f"Feature mismatch error: {e}")

if __name__ == "__main__":
    model, scaler = load_model_and_scaler()
    run_frontend(model, scaler)
