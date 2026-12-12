import streamlit as st
import joblib
import pandas as pd

# Page configuration

st.set_page_config(
page_title="Shipment Delay Prediction",
page_icon="📦",
layout="wide"
)

# Load saved files

model = joblib.load("decision_tree_model.pkl")
encoders = joblib.load("label_encoders.pkl")
model_columns = joblib.load("model_columns.pkl")

# App title

st.title("📦 Shipment Delay Prediction System")

st.write(
"Enter the shipment details below to predict "
"whether the shipment has a risk of late delivery."
)

st.divider()

st.subheader("Enter Shipment Details")

st.info("We will add the input fields in the next step.")
st.subheader("Model Input Columns")
st.write(model_columns)