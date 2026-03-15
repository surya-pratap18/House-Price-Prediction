import streamlit as st 
import numpy as np 
import joblib
# -----------------------------#
# Load Trained Models # -----------------------------#
# Make sure these .pkl files are in the same folder as this app.py file #
linear_model = joblib.load("linear_model.pkl")
ridge_model = joblib.load("ridge_model.pkl") 
lasso_model = joblib.load("lasso_model.pkl")
# -----------------------------# 
# Page Configuration 
# -----------------------------
st.set_page_config(page_title="House Price Prediction", layout="centered")
st.title("■ House Price Prediction App") 
st.write("Predict house prices using Linear, Ridge, and Lasso Regression models.")
# -----------------------------# 
# Sidebar - Model Selection 
# -----------------------------
model_choice = st.sidebar.selectbox(    
    "Select Regression Model",    
    ("Linear Regression", "Ridge Regression", "Lasso Regression") 
    )
st.header("Enter House Details")
# -----------------------------#
# Input Fields (Modify if your dataset has different features) 
# Ensure feature order matches training data #
# -----------------------------
area = st.number_input("Area (sq ft)", min_value=500, max_value=10000, step=50) 
bedrooms = st.number_input("Number of Bedrooms", min_value=1, max_value=10, step=1) 
bathrooms = st.number_input("Number of Bathrooms", min_value=1, max_value=10, step=1) 
stories = st.number_input("Number of Stories", min_value=1, max_value=5, step=1) 
parking = st.number_input("Parking Spaces", min_value=0, max_value=5, step=1)
# -----------------------------# Prediction # -----------------------------
if st.button("Predict Price"):
    # Create input array (must match training feature order)    
    input_data = np.array([[area, bedrooms, bathrooms, stories, parking,0,0,0,0,0,0,0,0,0]])
    if model_choice == "Linear Regression":        
        prediction = linear_model.predict(input_data)    
    elif model_choice == "Ridge Regression":        
        prediction = ridge_model.predict(input_data)   
    else:        
        prediction = lasso_model.predict(input_data)
    st.success(f"Predicted House Price: ■ {prediction[0]:,.2f}")
# -----------------------------# Footer # -----------------------------
st.markdown("---") 
st.markdown("Built with ❤■ using Streamlit")                       
