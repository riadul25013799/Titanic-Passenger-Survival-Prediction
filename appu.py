import streamlit as st
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Titanic Predictor")
st.title("🚢 Titanic Survival Predictor")

@st.cache_data
def load_data():
    df = pd.read_csv("titanic.csv")
    df['Age'] = df['Age'].fillna(df['Age'].median())
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
    df['Sex'] = df['Sex'].map({'male': 1, 'female': 0})
    df['Embarked'] = df['Embarked'].map({'C': 0, 'Q': 1, 'S': 2})
    return df

df = load_data()
X = df[['Pclass','Sex','Age','SibSp','Parch','Fare','Embarked']]
y = df['Survived']

@st.cache_resource
def train_model():
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    return model

model = train_model()

pclass = st.selectbox("Class", [1, 2, 3])
sex = st.selectbox("Sex", ["male", "female"])
age = st.slider("Age", 0, 80, 25)
sibsp = st.number_input("Siblings/Spouse", 0, 10, 0)
parch = st.number_input("Parents/Children", 0, 10, 0)
fare = st.number_input("Fare", 0.0, 512.0, 32.0)
embarked = st.selectbox("Embarked", ["C", "Q", "S"])

sex_val = 1 if sex == "male" else 0
emb_val = {"C": 0, "Q": 1, "S": 2}[embarked]

if st.button("Predict"):
    input_data = np.array([[pclass, sex_val, age, sibsp, parch, fare, emb_val]])
    prediction = model.predict(input_data)[0]
    if prediction == 1:
        st.success("Survived")
    else:
        st.error("Did not survive")
