"""
Student Performance Prediction — Streamlit App (Section 9)

Run with:
    streamlit run app.py

Loads the trained Random Forest model (model/random_forest_model.pkl) and its
matching metadata (feature columns, scaler, categorical options), presents
input fields for a student's demographic, engagement, and assessment data,
and returns a Pass/Fail prediction with a confidence score.
"""

import pickle

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Student Performance Prediction", page_icon="🎓", layout="centered")


@st.cache_resource
def load_model_and_metadata():
    with open("model/random_forest_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("model/model_metadata.pkl", "rb") as f:
        metadata = pickle.load(f)
    return model, metadata


model, metadata = load_model_and_metadata()
feature_cols = metadata["feature_cols"]
numeric_cols = metadata["numeric_cols"]
categorical_cols = metadata["categorical_cols"]
categorical_values = metadata["categorical_values"]

st.title("🎓 Student Performance Prediction")
st.caption(
    "Predicts whether a student will **Pass** or **Fail**, based on the Open University "
    "Learning Analytics Dataset (OULAD)."
)

st.divider()
st.subheader("Student Details")

col1, col2 = st.columns(2)

with col1:
    st.markdown("**Demographics**")
    gender = st.selectbox("Gender", categorical_values["gender"])
    region = st.selectbox("Region", categorical_values["region"])
    highest_education = st.selectbox("Highest Education", categorical_values["highest_education"])
    age_band = st.selectbox("Age Band", categorical_values["age_band"])
    disability = st.selectbox("Disability", categorical_values["disability"])
    imd_band = st.selectbox("IMD Band (deprivation index)", categorical_values["imd_band"])
    num_of_prev_attempts = st.number_input("Number of Previous Attempts", min_value=0, max_value=10, value=0)
    studied_credits = st.number_input("Studied Credits", min_value=0, max_value=1000, value=60)

with col2:
    st.markdown("**Engagement (VLE)**")
    total_clicks = st.slider("Total VLE Clicks", 0, 20000, 1500)
    active_days = st.slider("Number of Active Days", 0, 300, 40)
    avg_clicks_per_active_day = (total_clicks / active_days) if active_days > 0 else 0.0
    st.metric("Avg Clicks / Active Day", f"{avg_clicks_per_active_day:.2f}")

    st.markdown("**Assessments**")
    avg_assessment_score = st.slider("Average Assessment Score", 0, 100, 65)
    weighted_avg_score = st.slider("Weighted Average Score", 0, 100, 65)
    num_assessments_submitted = st.number_input("Number of Assessments Submitted", min_value=0, max_value=50, value=5)

st.divider()

if st.button("Predict Outcome", type="primary", use_container_width=True):
    # Build a single-row input matching the training feature schema.
    row = {c: 0 for c in feature_cols}
    row["gender_" + gender] = 1
    row["region_" + region] = 1
    row["highest_education_" + highest_education] = 1
    row["age_band_" + age_band] = 1
    row["disability_" + disability] = 1
    row["imd_band_" + imd_band] = 1

    row["num_of_prev_attempts"] = num_of_prev_attempts
    row["studied_credits"] = studied_credits
    row["total_clicks"] = total_clicks
    row["active_days"] = active_days
    row["avg_clicks_per_active_day"] = avg_clicks_per_active_day
    row["avg_assessment_score"] = avg_assessment_score
    row["num_assessments_submitted"] = num_assessments_submitted
    row["weighted_avg_score"] = weighted_avg_score

    X_input = pd.DataFrame([row])[feature_cols]

    # Any one-hot column that doesn't exist for this exact category value is
    # silently ignored (stays 0), which is fine since get_dummies covered all
    # categories seen during training.
    pred = model.predict(X_input)[0]
    proba = model.predict_proba(X_input)[0]
    confidence = proba[pred]

    label = "✅ Pass" if pred == 1 else "❌ Fail"
    st.subheader(f"Prediction: {label}")
    st.progress(float(confidence))
    st.write(f"**Confidence:** {confidence * 100:.1f}%")

    with st.expander("See prediction probabilities"):
        st.write(f"Probability of Fail: {proba[0] * 100:.1f}%")
        st.write(f"Probability of Pass: {proba[1] * 100:.1f}%")

st.divider()
show_importance = st.checkbox("Show feature importance chart", value=False)
if show_importance:
    st.image("model/feature_importance.png", caption="Top features driving predictions (Random Forest)")

with st.expander("Model performance (test set)"):
    st.write(f"Random Forest test accuracy: **{metadata['rf_test_accuracy'] * 100:.1f}%**")
    st.write(f"Logistic Regression (baseline) test accuracy: **{metadata['lr_test_accuracy'] * 100:.1f}%**")
    st.image("model/confusion_matrix.png", caption="Random Forest — Confusion Matrix")
