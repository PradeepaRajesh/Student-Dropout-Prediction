import streamlit as st
import pandas as pd
import joblib

if "logged_in" not in st.session_state:
    st.warning("Please login first")
    st.stop()

model = joblib.load("model/dropout_model.pkl")

st.set_page_config(page_title="Risk Prediction", page_icon="📊")

st.title("📊 Dropout Risk Prediction")

with st.form("risk_form"):
    G1 = st.slider("G1 Grade", 0, 20, 10)
    G2 = st.slider("G2 Grade", 0, 20, 10)
    absences = st.number_input("Absences", 0, 100, 5)
    failures = st.number_input("Past Failures", 0, 5, 0)
    studytime = st.slider("Study Time (1–4)", 1, 4, 2)
    health = st.slider("Health (1–5)", 1, 5, 3)
    famrel = st.slider("Family Relationship (1–5)", 1, 5, 3)
    Medu = st.slider("Mother's Education", 0, 4, 2)
    Fedu = st.slider("Father's Education", 0, 4, 2)
    goout = st.slider("Going Out Frequency", 1, 5, 3)

    submit = st.form_submit_button("Predict")

if submit:
    df = pd.DataFrame(
        [[absences, G1, G2, failures, studytime,
          health, famrel, Medu, Fedu, goout]],
        columns=['absences','G1','G2','failures','studytime',
                 'health','famrel','Medu','Fedu','goout']
    )

    prob = model.predict_proba(df)[0][1]

    if prob >= 0.7:
        st.error(f"🔴 High Risk ({prob:.2f})")
        st.write("📢 Immediate counseling recommended")
    elif prob >= 0.4:
        st.warning(f"🟡 Medium Risk ({prob:.2f})")
        st.write("📢 Monitor academic progress")
    else:
        st.success(f"🟢 Low Risk ({prob:.2f})")
        st.write("📢 Keep up the good work")
