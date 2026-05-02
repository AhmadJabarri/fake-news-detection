import streamlit as st

st.title("📰 Fake News Detector")

text = st.text_area("Paste news here")

if st.button("Predict"):
    st.write("Model not connected yet — next step")