import streamlit as st
import pandas as pd
import numpy as np
import joblib
from PIL import Image

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title='Life Expectancy Prediction',
    page_icon='🌍',
    layout='wide'
)

# ---------------- LOAD MODEL ----------------
model = joblib.load('models/best_model.pkl')
scaler = joblib.load('models/scaler.pkl')

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.main {
    background-color: #f4f8fb;
}

h1 {
    color: #0E4C92;
    text-align: center;
    font-size: 45px !important;
}

.stButton>button {
    background-color: #0E4C92;
    color: white;
    border-radius: 10px;
    height: 3em;
    width: 100%;
    font-size: 18px;
    font-weight: bold;
}

.stButton>button:hover {
    background-color: #1565C0;
    color: white;
}

.prediction-box {
    background-color: #dff6dd;
    padding: 20px;
    border-radius: 12px;
    text-align: center;
    font-size: 28px;
    color: #1B5E20;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER IMAGE ----------------
st.image(
    'https://images.unsplash.com/photo-1506744038136-46273834b3fb',
    width=900
)

# ---------------- TITLE ----------------
st.title('🌍 Life Expectancy Prediction App')

st.markdown(
    """
    Predict the life expectancy of a country using healthcare,
    economic, and demographic indicators.
    """
)

# ---------------- INPUT SECTION ----------------
st.subheader('📋 Enter Input Details')

col1, col2, col3 = st.columns(3)
with col1:
    country = st.number_input('Country Encoded Value', min_value=0.0)
    year = st.number_input('Year', min_value=1900)
    status = st.number_input('Status Encoded Value', min_value=0.0)
    adult_mortality = st.number_input('Adult Mortality', min_value=0.0)
    infant_deaths = st.number_input('Infant deaths', min_value=0.0)
    alcohol = st.number_input('Alcohol', min_value=0.0)
    percentage_expenditure = st.number_input('Percentage expenditure', min_value=0.0)
with col2:
    hepatitis_b = st.number_input('Hepatitis B', min_value=0.0)
    measles = st.number_input('Measles', min_value=0.0)
    bmi = st.number_input('BMI', min_value=0.0)
    under_five_deaths = st.number_input('Under-five deaths', min_value=0.0)
    polio = st.number_input('Polio', min_value=0.0)
    total_expenditure = st.number_input('Total expenditure', min_value=0.0)
    diphtheria = st.number_input('Diphtheria', min_value=0.0)
with col3:
    hiv = st.number_input('HIV/AIDS', min_value=0.0)
    gdp = st.number_input('GDP', min_value=0.0)
    population = st.number_input('Population', min_value=0.0)
    thinness_1_19 = st.number_input('Thinness 1-19 years', min_value=0.0)
    thinness_5_9 = st.number_input('Thinness 5-9 years', min_value=0.0)
    income_comp = st.number_input('Income composition of resources', min_value=0.0)
    schooling = st.number_input('Schooling', min_value=0.0)

# ---------------- CREATE INPUT DATAFRAME ----------------
input_data = pd.DataFrame([[
    country,
    year,
    status,
    adult_mortality,
    infant_deaths,
    alcohol,
    percentage_expenditure,
    hepatitis_b,
    measles,
    bmi,
    under_five_deaths,
    polio,
    total_expenditure,
    diphtheria,
    hiv,
    gdp,
    population,
    thinness_1_19,
    thinness_5_9,
    income_comp,
    schooling
]], columns=[
    'Country',
    'Year',
    'Status',
    'Adult Mortality',
    'infant deaths',
    'Alcohol',
    'percentage expenditure',
    'Hepatitis B',
    'Measles',
    'BMI',
    'under-five deaths',
    'Polio',
    'Total expenditure',
    'Diphtheria',
    'HIV/AIDS',
    'GDP',
    'Population',
    'thinness  1-19 years',
    'thinness 5-9 years',
    'Income composition of resources',
    'Schooling'
])
# ---------------- PREDICTION ----------------
if st.button('🔍 Predict Life Expectancy'):

    # Scale Input
    input_scaled = scaler.transform(input_data)

    # Predict
    prediction = model.predict(input_scaled)

    # Display Result
    st.markdown(
        f"""
        <div class='prediction-box'>
            🌟 Predicted Life Expectancy: {prediction[0]:.2f} Years
        </div>
        """,
        unsafe_allow_html=True
    )
# ---------------- FOOTER ----------------
st.markdown('---')
st.markdown(
    """
    <center>
    Developed using Streamlit & Machine Learning 🚀
    </center>
    """,
    unsafe_allow_html=True
)
