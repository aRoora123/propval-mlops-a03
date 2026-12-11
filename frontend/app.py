import os
import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="PropVal Analytics", page_icon="🏠", layout="wide")
st.title("PropVal Analytics")
st.caption("California Housing Value Prediction")

st.subheader("Enter Housing Features")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    with col1:
        medinc = st.number_input("Median Income", value=5.0)
        houseage = st.number_input("House Age", min_value=0.0, value=20.0)
        averooms = st.number_input("Average Rooms", min_value=0.01, value=5.0)
        avebedrms = st.number_input("Average Bedrooms", value=1.0)
    with col2:
        population = st.number_input("Population", min_value=0.01, value=1000.0)
        aveoccup = st.number_input("Average Occupancy", min_value=0.01, value=3.0)
        latitude = st.number_input("Latitude", min_value=32.0, max_value=42.5, value=36.0)
        longitude = st.number_input("Longitude", min_value=-125.0, max_value=-114.0, value=-120.0)

    submitted = st.form_submit_button("Predict House Value")

if submitted:
    payload = {
        "MedInc": medinc, "HouseAge": houseage, "AveRooms": averooms,
        "AveBedrms": avebedrms, "Population": population, "AveOccup": aveoccup,
        "Latitude": latitude, "Longitude": longitude
    }
    try:
        response = requests.post(f"{API_BASE_URL}/predict", json=payload, timeout=30)
        if response.status_code == 422:
            st.error("HTTP 422 — Validation Error")
            st.json(response.json())
        else:
            response.raise_for_status()
            result = response.json()
        st.success(f"Predicted Median House Value: {result[chr(112)+chr(114)+chr(101)+chr(100)+chr(105)+chr(99)+chr(116)+chr(101)+chr(100)+chr(95)+chr(109)+chr(101)+chr(100)+chr(105)+chr(97)+chr(110)+chr(95)+chr(118)+chr(97)+chr(108)+chr(117)+chr(101)]:.4f}")
        st.write(f"Model version: {result[chr(109)+chr(111)+chr(100)+chr(101)+chr(108)+chr(95)+chr(118)+chr(101)+chr(114)+chr(115)+chr(105)+chr(111)+chr(110)]}")
        st.write(f"Latency: {result[chr(108)+chr(97)+chr(116)+chr(101)+chr(110)+chr(99)+chr(121)+chr(95)+chr(109)+chr(115)]:.2f} ms")
    except requests.RequestException as exc:
        st.error(f"API request failed: {exc}")

st.divider()
st.subheader("Model and Batch Statistics")

col1, col2 = st.columns(2)
with col1:
    if st.button("Refresh Model Information"):
        try:
            info = requests.get(f"{API_BASE_URL}/model/info", timeout=10).json()
            st.json(info)
        except requests.RequestException as exc:
            st.error(str(exc))

with col2:
    if st.button("Refresh Batch and Serving Stats"):
        try:
            stats = requests.get(f"{API_BASE_URL}/stats", timeout=10).json()
            st.json(stats)
        except requests.RequestException as exc:
            st.error(str(exc))

if st.button("Reload Champion Model"):
    try:
        response = requests.post(f"{API_BASE_URL}/model/reload", timeout=30)
        response.raise_for_status()
        st.success(response.json())
    except requests.RequestException as exc:
        st.error(f"Reload failed: {exc}")
