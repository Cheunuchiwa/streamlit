import streamlit as st
import joblib
model=joblib.load('linear_regression.pkl')
scaler=joblib.load('scaler.pkl')

st.title("simulation des scores")
st.write("entrez le nombre d heure etudier pour avoir le score")
hour=st.number_input('hours_studies: ',min_value=0,step=1)
if st.button('predict'):
    try:
        data=[[hour]]
        scaled_data=scaler.transform(data)
        prediction=model.predict(scaled_data)
        st.write(f"la prediction est : {prediction[0]}")
    except Exception as e:
        st.error(f"error {e}")
