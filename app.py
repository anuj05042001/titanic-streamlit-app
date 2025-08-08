import streamlit as st
import pandas as pd
import numpy as np
import pickle

st.set_page_config(page_title="Titanic Survival Predictor", layout="centered")

# Load model
model = pickle.load(open("model.pkl", "rb"))

# Title
st.title("🚢 Titanic Survival Predictor")

# User Inputs
pclass = st.selectbox("Passenger Class", [1, 2, 3])
age = st.slider("Age", 1, 80, 25)
sibsp = st.number_input("Siblings/Spouses Aboard", 0, 10, 0)
parch = st.number_input("Parents/Children Aboard", 0, 10, 0)
fare = st.number_input("Fare Paid", 0.0, 500.0, 30.0)
sex = st.selectbox("Sex", ["male", "female"])
embarked = st.selectbox("Port of Embarkation", ["S", "C", "Q"])

# Convert inputs to model format
def preprocess_input():
    sex_male = 1 if sex == "male" else 0
    embarked_Q = 1 if embarked == "Q" else 0
    embarked_S = 1 if embarked == "S" else 0

    input_data = np.array([[pclass, age, sibsp, parch, fare, sex_male, embarked_Q, embarked_S]])
    return input_data

# Predict button
if st.button("Predict"):
    pred = model.predict(preprocess_input())[0]
    st.success("🎉 Prediction: Survived" if pred == 1 else "💀 Prediction: Did Not Survive")
