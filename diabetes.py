# app.py

import streamlit as st
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

# Title
st.set_page_config(page_title="Diabetes Predictor", layout="centered")
st.title("🩺 Diabetes Prediction App")

st.write("Enter patient details to predict diabetes risk")

# Sample dataset
data = {
    'Glucose': [85, 90, 120, 130, 150, 160, 170, 180, 200, 210],
    'BMI': [22, 25, 28, 30, 32, 35, 36, 38, 40, 42],
    'Diabetes': [0,0,0,1,1,1,1,1,1,1]
}

df = pd.DataFrame(data)

X = df[['Glucose', 'BMI']]
y = df['Diabetes']

# Train model
model = LogisticRegression()
model.fit(X, y)

# Sidebar inputs
st.sidebar.header("🧾 Input Details")

glucose = st.sidebar.slider("Glucose Level", 70, 220, 120)
bmi = st.sidebar.slider("BMI", 15, 45, 25)

# Prediction button
if st.button("Predict"):
    input_data = np.array([[glucose, bmi]])
    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("🔍 Result")

    if prediction[0] == 1:
        st.error(f"High Risk of Diabetes ⚠️\nProbability: {probability:.2f}")
    else:
        st.success(f"Low Risk of Diabetes ✅\nProbability: {probability:.2f}")

# Show dataset
if st.checkbox("Show Dataset"):
    st.write(df)