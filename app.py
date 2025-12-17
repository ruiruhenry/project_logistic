import streamlit as st
import pandas as pd
import numpy as np
import joblib

#load the model
model=joblib.load('project_model.pkl')
scaler= joblib.load('scaler.pkl')

st.title("Mental Health Issues Treatment Prediction")

st.write("Please enter patients details below:")

self_employed_encoded=st.selectbox("Self Employed (0=No, 1=Yes)", [0,1])	
family_history_encoded=st.selectbox("Family history (0=No, 1=Yes)", [0,1])	
treatment_encoded=st.selectbox("Treatment (0=No, 1=Yes)", [0,1])	
Coping_Struggles_encoded=st.selectbox("Coping Struggles (0=No, 1=Yes)", [0,1])	
Occupation_Corporate=st.selectbox("Occupation_Corporate (0=No, 1=Yes)", [0,1])
Occupation_Housewife=st.selectbox("Occupation_Housewife (0=No, 1=Yes)", [0,1])
Occupation_Others=st.selectbox("Occupation_Others (0=No, 1=Yes)", [0,1])
Occupation_Student=st.selectbox("Occupation_Student (0=No, 1=Yes)", [0,1])	
Days_Indoors_15-30days=st.selectbox("Days_Indoors_15-30 days (0=No, 1=Yes)", [0,1])
Days_Indoors_31-60 days=st.selectbox("Days_Indoors_31-60 days (0=No, 1=Yes)", [0,1])
Days_Indoors_Go out Every day=st.selectbox("Days_Indoors_Go out Every day (0=No, 1=Yes)", [0,1])
Days_Indoors_More than 2 months=st.selectbox("Days_Indoors_More than 2 months (0=No, 1=Yes)", [0,1])	
Growing_Stress_No=st.selectbox("Growing_Stress_No (0=No, 1=Yes)", [0,1])
Growing_Stress_Yes=st.selectbox("Growing_Stress_Yes (0=No, 1=Yes)", [0,1])
Changes_Habits_No=st.selectbox("Changes_Habits_No (0=No, 1=Yes)", [0,1])
Changes_Habits_Yes=st.selectbox("Changes_Habits_Yes (0=No, 1=Yes)", [0,1])
Mental_Health_History_No=st.selectbox("Mental_Health_History_No (0=No, 1=Yes)", [0,1])
Mental_Health_History_Yes=st.selectbox("Mental_Health_History_Yes (0=No, 1=Yes)", [0,1])
Mood_Swings_Low=st.selectbox("Mood_Swings_Low (0=No, 1=Yes)", [0,1])
Mood_Swings_Medium=st.selectbox("Mood_Swings_Medium (0=No, 1=Yes)", [0,1])
Work_Interest_No=st.selectbox("Work_Interest_No (0=No, 1=Yes)", [0,1])
Work_Interest_Yes=st.selectbox("Work_Interest_Yes (0=No, 1=Yes)", [0,1])
Social_Weakness_No=st.selectbox("Social_Weakness_No (0=No, 1=Yes)", [0,1])
Social_Weakness_Yes=st.selectbox("Social_Weakness_Yes (0=No, 1=Yes)", [0,1])
mental_health_interview_No=st.selectbox("mental_health_interview_No (0=No, 1=Yes)", [0,1])
mental_health_interview_Yes=st.selectbox("mental_health_interview_Yes (0=No, 1=Yes)", [0,1])
care_options_Not sure=st.selectbox("care_options_Not sure (0=No, 1=Yes)", [0,1])
care_options_Yes=st.selectbox("care_options_Yes (0=No, 1=Yes)", [0,1])


if st.button("Predict Treatment"):
	input_data=pd.DataFrame({
		'self_employed_encoded': [self_employed_encoded],
		'family_history_encoded': [family_history_encoded],
		'treatment_encoded': [treatment_encoded],
		'Coping_Struggles_encoded': [Coping_Struggles_encoded],
		'Occupation_Corporate': [Occupation_Corporate],
		'Occupation_Housewife': [Occupation_Housewife],
		'Occupation_Others': [Occupation_Others],
		'Occupation_Student': [Occupation_Student],
		'Days_Indoors_15-30 days': [Days_Indoors_15-30 days],
		'Days_Indoors_31-60 days': [Days_Indoors_31-60 days],
		'Days_Indoors_Go out Every day': [Days_Indoors_Go out Every day],
		'Days_Indoors_More than 2 months': [Days_Indoors_More than 2 months],
		'Growing_Stress_No': [Growing_Stress_No],
		'Growing_Stress_Yes': [Growing_Stress_Yes],
		'Changes_Habits_No': [Changes_Habits_No],
		'Changes_Habits_Yes': [Changes_Habits_Yes],
		'Mental_Health_History_No': [Mental_Health_History_No],
		'Mental_Health_History_Yes': [Mental_Health_History_Yes],
		'Mood_Swings_Low': [Mood_Swings_Low],
		'Mood_Swings_Medium': [Mood_Swings_Medium],
		'Work_Interest_No': [Work_Interest_No],
		'Work_Interest_Yes': [Work_Interest_Yes],
		'Social_Weakness_No': [Social_Weakness_No],
		'Social_Weakness_Yes': [Social_Weakness_Yes],
		'mental_health_interview_No': [mental_health_interview_No],
		'mental_health_interview_Yes': [mental_health_interview_Yes],
		'care_options_Not sure': [care_options_Not sure],
		'care_options_Yes': [care_options_Yes],
		
    })

input_data_scaled=scaler.transform(input_data)

prediction=model.predict(input_data_scaled)[0]
