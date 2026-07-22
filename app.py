import streamlit as st
import joblib
import pandas as pd

# Load trained model
model = joblib.load("model/dropout_model.pkl")

# Page config
st.set_page_config(
    page_title="DropGuard",
    page_icon="🎓",
    layout="centered"
)

# Sidebar
st.sidebar.title("🎓 DropGuard")
st.sidebar.write("Student Dropout Risk Prediction")
page = st.sidebar.radio("Navigate", ["🏠 Home", "📊 Predict Risk", "ℹ️ About"])

# ---------------- HOME PAGE ----------------
if page == "🏠 Home":
    st.title("🎓 DropGuard")
    st.subheader("Early Student Dropout Detection System")

    st.markdown("""
    **DropGuard** helps institutions identify students who are at risk of dropping out  
    using machine learning and academic indicators.

    ### 🚀 Why DropGuard?
    - Early detection of at-risk students
    - Data-driven decision making
    - Supports counseling and mentoring

    ### 🔍 Key Factors Used
    - Academic performance (G1, G2)
    - Attendance (Absences)
    - Study habits & behavior
    """)

# ---------------- PREDICTION PAGE ----------------
elif page == "📊 Predict Risk":
    st.title("📊 Predict Student Dropout Risk")
    st.write("Fill in the student details below:")

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            G1 = st.slider("📘 G1 (First Period Grade)", 0, 20, 10)
            G2 = st.slider("📗 G2 (Second Period Grade)", 0, 20, 10)
            absences = st.number_input("📅 Absences", 0, 100, 5)
            failures = st.number_input("❌ Past Failures", 0, 5, 0)

        with col2:
            studytime = st.slider("⏱ Study Time (1–4)", 1, 4, 2)
            health = st.slider("❤️ Health (1–5)", 1, 5, 3)
            famrel = st.slider("👨‍👩‍👧 Family Relationship (1–5)", 1, 5, 3)
            goout = st.slider("🎉 Going Out Frequency (1–5)", 1, 5, 3)

        Medu = st.slider("🎓 Mother's Education (0–4)", 0, 4, 2)
        Fedu = st.slider("🎓 Father's Education (0–4)", 0, 4, 2)

        submit = st.form_submit_button("🔍 Predict Risk")

    if submit:
        input_df = pd.DataFrame(
            [[absences, G1, G2, failures, studytime,
              health, famrel, Medu, Fedu, goout]],
            columns=['absences','G1','G2','failures','studytime',
                     'health','famrel','Medu','Fedu','goout']
        )

        prob = model.predict_proba(input_df)[0][1]

        st.subheader("📌 Prediction Result")

        if prob >= 0.7:
            st.error(f"🔴 **High Dropout Risk**\n\nProbability: {prob:.2f}")
            st.write("📢 **Action:** Immediate counseling & academic support required")
        elif prob >= 0.4:
            st.warning(f"🟡 **Medium Dropout Risk**\n\nProbability: {prob:.2f}")
            st.write("📢 **Action:** Monitor progress and provide mentoring")
        else:
            st.success(f"🟢 **Low Dropout Risk**\n\nProbability: {prob:.2f}")
            st.write("📢 **Action:** Student is progressing well")

# ---------------- ABOUT PAGE ----------------
else:
    st.title("ℹ️ About DropGuard")
    st.markdown("""
    **DropGuard** is a machine learning project developed to support early
    intervention in education systems.

    ### 🧠 Model
    - Random Forest Classifier
    - Accuracy: ~96%
    - ROC-AUC: ~0.99

    ### 🛠 Technologies
    - Python
    - Scikit-learn
    - Pandas
    - Streamlit

    ### 🎯 Use Case
    - Colleges & Schools
    - Academic counselors
    - Education analytics
    """)
