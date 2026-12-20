import streamlit as st

import pandas as pd

import joblib

st.set_page_config(page_title = "marvellois infosystems Dashboard")
st.title("Marvelloys infosystem by Piyush Khairnar")

st.header("Customer churn header")

st.write("Machine learning application dashboard")

model = joblib.load("Marvellous_customer_churn.pkl")

st.subheader("Enter customer detils ")

age = st.number_input("Customer age ",min_value = 1)

tanur = st.number_input("Tanur(in months) ",min_value = 0)

charges = st.number_input("monthly charges  ",min_value = 0)

calls = st.number_input("support calls ",min_value = 0)

if st.button("Predict churn"):
    
    new_customer =pd.DataFrame({
        "Age":[age],
        "Tenure":[tanur],
        "MonthlyCharges":[charges],
        "SupportCalls":[calls]
    }) 
    prediction = model.predict(new_customer)[0]
    
    if prediction == 1:
        st.error("Customer is likely to churn")

    else:
        st.success("Customer is likely to churn")

st.divider()
st.caption("Marvellous infosystems dashboard")
