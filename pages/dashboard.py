import streamlit as st

if "logged_in" not in st.session_state:
    st.warning("Please login first")
    st.stop()

st.set_page_config(page_title="Dashboard", page_icon="🏠")

st.title("🏠 Student Dashboard")

st.write(f"Welcome, **{st.session_state['user']}** 👋")

st.markdown("""
### 📌 Available Services
- 📊 Predict Dropout Risk
- 📄 View Academic Status
- 🧠 Counseling Recommendations
""")

if st.button("🔍 Predict Dropout Risk"):
    st.switch_page("pages/riskprediction.py")

if st.button("🚪 Logout"):
    st.session_state.clear()
    st.switch_page("pages/login.py")
