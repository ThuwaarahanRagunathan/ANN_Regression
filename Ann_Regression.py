import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder,OneHotEncoder,StandardScaler
import pickle
from tensorflow.keras.models import load_model

# Load the model 
model = load_model('ANN_Regression.h5')

#Load all the prepreocessing
with open ('LE.pkl','rb') as file:
    LE_Gender = pickle.load(file)

with open ('OH.pkl','rb') as file:
    OH_Encoding = pickle.load(file)

with open('SS.pkl','rb') as file:
    StandardScaler = pickle.load(file)

#Streamlit app
st.title("Est salary Prediction")

#User input
## Need to Encode
Gender = st.selectbox("Gender",LE_Gender.classes_)
Geography = st.selectbox("Geography",OH_Encoding.categories_[0])

## Direct input
Age = st.slider("Age",18,95)
CreditScore = st.number_input('CreditScore')
Tenure = st.slider("Tenure",0,10)
Balance = st.number_input("Balance")
NumOfProducts = st.slider("NumOfProducts",1,4)
HasCrCard = st.selectbox("HasCrCard",[0,1])
IsActiveMember = st.selectbox("IsActiveMember",[0,1])
#EstimatedSalary = st.number_input("EstimatedSalary")


##prepare input data
input_data = pd.DataFrame({ 
    "CreditScore":[CreditScore],
    #"Gender":[Gender],Need to label encode
    "Gender":[LE_Gender.transform([Gender])[0]],
    "Age":[Age], 
    "Tenure":[Tenure],
    "Balance":[Balance],
    "NumOfProducts":[NumOfProducts],
    "HasCrCard":[HasCrCard],
    "IsActiveMember":[IsActiveMember],
    #"EstimatedSalary":[EstimatedSalary]
})

OH_Encodder_Geography = OH_Encoding.transform([[Geography]])
OH_Encodder_Geography = pd.DataFrame(OH_Encodder_Geography.toarray(),columns=OH_Encoding.get_feature_names_out(["Geography"]))

input_data = pd.concat([input_data.reset_index(drop=True),OH_Encodder_Geography],axis=1)

input_data_Scaled = StandardScaler.transform(input_data)


prediction = model.predict(input_data_Scaled)
prediction_prob = prediction[0][0]

st.write(f"EstimatedSalary:{prediction_prob:.2f}")
