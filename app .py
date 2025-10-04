# -*- coding: utf-8 -*-
"""
Created on Thu Sep 25 10:14:20 2025

@author: Admin
"""

import os
import joblib
import pandas as pd
import streamlit as st

# Path to the model file (must be in the same folder as app.py)
model_file = os.path.join(os.path.dirname(__file__), "car_sales_data.pkl")

# Load the trained model safely
if not os.path.exists(model_file):
    st.error("❌ Model file not found! Please upload 'car_sales_data.pkl' to the repo.")
    loaded_model = None
else:
    try:
        loaded_model = joblib.load(model_file)
    except Exception as e:
        st.error(f"⚠️ Could not load model: {e}")
        loaded_model = None


# Function to predict car price
def car_price_prediction(engine_size, year_of_manufacture, mileage):
    new_car = pd.DataFrame([{
        "Year of manufacture": year_of_manufacture,
        "Engine size": engine_size,
        "Mileage": mileage
    }])
    predicted_price = loaded_model.predict(new_car)
    return predicted_price[0]


# Main Streamlit app
def main():
    st.set_page_config(page_title="Car Price Predictor", page_icon="🚗", layout="centered")
    st.title('🚗 Car Price Prediction System')

    # Input fields
    engine_size = st.text_input('Enter the Engine size (e.g., 2.0)')
    year_of_manufacture = st.text_input('Enter the Year of Manufacture (e.g., 2020)')
    mileage = st.text_input('Enter the Mileage (e.g., 5000)')

    if st.button('🔮 Predict Price'):
        if loaded_model is None:
            st.error("⚠️ Model not loaded. Please upload the model file.")
            return

        try:
            # Convert inputs
            engine_size = float(engine_size)
            year_of_manufacture = int(year_of_manufacture)
            mileage = float(mileage)

            # Prediction
            price = car_price_prediction(engine_size, year_of_manufacture, mileage)
            st.success(f'The predicted price for the car is: **${price:.2f}**')
        except ValueError:
            st.error("⚠️ Please enter valid numeric values for Engine size, Year, and Mileage.")
        except Exception as e:
            st.error(f"⚠️ Prediction failed: {str(e)}")

    