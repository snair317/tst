import streamlit as st
import numpy as np
import joblib

# 1. Load the trained model file
model = joblib.load("house_price_model.pkl")

st.title("House Price Prediction (Lakhs)")
st.write("Enter house details and click Predict.")

# 2. Take user inputs
area_sqft = st.number_input("Area (sqft)", min_value=200.0, max_value=10000.0, value=1200.0, step=50.0)
bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=3, step=1)
bathrooms = st.number_input("Bathrooms", min_value=1, max_value=10, value=2, step=1)
age_years = st.number_input("Age of House (years)", min_value=0.0, max_value=100.0, value=10.0, step=1.0)
distance_city_km = st.number_input("Distance to City Center (km)", min_value=0.1, max_value=100.0, value=12.0, step=0.5)

# 3. Predict button
if st.button("Predict Price"):
    X = np.array([[area_sqft, bedrooms, bathrooms, age_years, distance_city_km]])
    pred = model.predict(X)[0]
    st.success(f"Estimated Price: {pred:.2f} lakhs")
