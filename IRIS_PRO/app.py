import streamlit as st
#st.title("Hello world")
import numpy as np
import pickle

with open("model_iris.pkl", 'rb') as f:
    model = pickle.load(f)

st.title("iris Flower Prediction")
id = st.slider("Index values",1.0,5.0)
speal_lenght = st.slider("Speal length(CM)",4.0,8.0)
speal_width = st.slider("Speal width(CM)",4.0,8.0)
petal_lenght = st.slider("Petal length(CM)",4.0,8.0)
petal_width = st.slider("Petal Width(CM)",4.0,8.0)

if st.button("Prediction"):
    input_data = np.array([[id,speal_lenght,speal_width,
                            petal_lenght,petal_width]])
    prediction = model.predict(input_data)
    species = ['setosa','Versicolor','Virginica']
    st.success(f"Predictes IRIS Species:{species[prediction[0]]}")