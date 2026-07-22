import streamlit as st

st.set_page_config(page_title="Login", page_icon="🔐")

st.title("🔐 Student Portal Login")

st.write("Login to access your student dashboard")

username = st.text_input("Username")
password = st.text_input("Password", type="password")

if st.button("Login"):
    if username == "student" and password == "1234":
        st.success("Login successful ✅")
        st.session_state["logged_in"] = True
        st.session_state["user"] = username
        st.switch_page("pages/dashboard.py")
    else:
        st.error("Invalid credentials ❌")

st.info("Demo credentials → username: student | password: 1234")
