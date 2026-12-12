import streamlit as st
import joblib
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="Shipment Delay Prediction",
    page_icon="📦",
    layout="wide"
)

# Load saved model and columns
model = joblib.load("decision_tree_model.pkl")
model_columns = joblib.load("model_columns.pkl")

# Original category-to-number mappings
category_mappings = {
    "Type": {
        "CASH": 0,
        "DEBIT": 1,
        "PAYMENT": 2,
        "TRANSFER": 3
    },

    "Category Name": {
        "Accessories": 0,
        "As Seen on  TV!": 1,
        "Cardio Equipment": 2,
        "Children's Clothing": 3,
        "Cleats": 4,
        "Computers": 5,
        "Consumer Electronics": 6,
        "Crafts": 7,
        "DVDs": 8,
        "Electronics": 9,
        "Fishing": 10,
        "Fitness Accessories": 11,
        "Baby ": 12,
        "Garden": 13,
        "Girls' Apparel": 14,
        "Golf Apparel": 15,
        "Golf Bags & Carts": 16,
        "Golf Balls": 17,
        "Golf Gloves": 18,
        "Golf Shoes": 19,
        "Health and Beauty": 20,
        "Hockey": 21,
        "Hunting & Shooting": 22,
        "Baseball & Softball": 23,
        "Indoor/Outdoor Games": 24,
        "Kids' Golf Clubs": 25,
        "Lacrosse": 26,
        "Men's Clothing": 27,
        "Men's Footwear": 28,
        "Men's Golf Clubs": 29,
        "Music": 30,
        "Pet Supplies": 31,
        "Shop By Sport": 32,
        "Soccer": 33,
        "Basketball": 34,
        "Sporting Goods": 35,
        "Strength Training": 36,
        "Tennis & Racquet": 37,
        "Toys": 38,
        "Trade-In": 39,
        "Video Games": 40,
        "Water Sports": 41,
        "Women's Apparel": 42,
        "Women's Clothing": 43,
        "Women's Golf Clubs": 44,
        "Books ": 45,
        "Boxing & MMA": 46,
        "CDs ": 47,
        "Cameras ": 48,
        "Camping & Hiking": 49
    },

    "Customer Segment": {
        "Consumer": 0,
        "Corporate": 1,
        "Home Office": 2
    },

    "Department Name": {
        "Apparel": 0,
        "Book Shop": 1,
        "Technology": 2,
        "Discs Shop": 3,
        "Fan Shop": 4,
        "Fitness": 5,
        "Footwear": 6,
        "Golf": 7,
        "Health and Beauty ": 8,
        "Outdoors": 9,
        "Pet Shop": 10
    },

    "Market": {
        "Africa": 0,
        "Europe": 1,
        "LATAM": 2,
        "Pacific Asia": 3,
        "USCA": 4
    },

    "Order Region": {
        "Canada": 0,
        "Caribbean": 1,
        "Northern Europe": 2,
        "Oceania": 3,
        "South America": 4,
        "South Asia": 5,
        "South of  USA ": 6,
        "Southeast Asia": 7,
        "Southern Africa": 8,
        "Southern Europe": 9,
        "US Center ": 10,
        "West Africa": 11,
        "Central Africa": 12,
        "West Asia": 13,
        "West of USA ": 14,
        "Western Europe": 15,
        "Central America": 16,
        "Central Asia": 17,
        "East Africa": 18,
        "East of USA": 19,
        "Eastern Asia": 20,
        "Eastern Europe": 21,
        "North Africa": 22
    },

    "Shipping Mode": {
        "First Class": 0,
        "Same Day": 1,
        "Second Class": 2,
        "Standard Class": 3
    }
}

# App title
st.title("📦 Shipment Delay Prediction System")

st.write(
    "Enter the shipment details below to predict "
    "whether the shipment has a risk of late delivery."
)

st.divider()

st.subheader("Shipment Details")

# Collect user inputs
user_input = {}

st.markdown("### Categorical Information")

col1, col2 = st.columns(2)

for i, (column, mapping) in enumerate(category_mappings.items()):
    with (col1 if i % 2 == 0 else col2):
        selected_value = st.selectbox(
            column,
            list(mapping.keys())
        )
        user_input[column] = mapping[selected_value]

st.divider()

st.markdown("### Numerical Information")

numerical_columns = [
    "Days for shipment (scheduled)",
    "Benefit per order",
    "Sales per customer",
    "Category Id",
    "Department Id",
    "Latitude",
    "Longitude",
    "Order Item Cardprod Id",
    "Order Item Discount",
    "Order Item Discount Rate",
    "Order Item Id",
    "Order Item Product Price",
    "Order Item Profit Ratio",
    "Order Item Quantity",
    "Sales",
    "Order Item Total",
    "Order Profit Per Order",
    "Product Card Id",
    "Product Category Id",
    "Product Price",
    "Product Status"
]

col1, col2 = st.columns(2)

for i, column in enumerate(numerical_columns):
    with (col1 if i % 2 == 0 else col2):
        user_input[column] = st.number_input(
            column,
            value=0.0
        )

st.divider()

# Prediction button
if st.button("Predict Delivery Risk", type="primary"):

    input_data = pd.DataFrame([user_input])

    input_data = input_data[model_columns]

    prediction = model.predict(input_data)[0]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("⚠️ High Risk of Late Delivery")
        st.write(
            "The model predicts that this shipment "
            "is associated with late-delivery risk."
        )

    else:
        st.success("✅ Low Risk of Late Delivery")
        st.write(
            "The model predicts that this shipment "
            "is not associated with late-delivery risk."
        )
