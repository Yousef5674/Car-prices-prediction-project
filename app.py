from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='Car Price Predictor', page_icon='🚗', layout='wide')

@st.cache_resource
def load_model():
    return joblib.load(ROOT / 'artifacts/model.joblib')

if not (ROOT / 'artifacts/model.joblib').exists():
    st.error('Model not found. Run `python train.py` from the project folder first.')
    st.stop()
bundle = load_model()
opts, ranges = bundle['options'], bundle['ranges']
st.title('🚗 Car Price Predictor')
st.write('Enter the vehicle specifications to estimate its price using a trained regression model.')
left, right = st.columns(2)
with left:
    brand = st.selectbox('Brand', opts['Brand'])
    model = st.selectbox('Car model', bundle['pairs'][brand])
    year = st.number_input('Year', int(ranges['Year']['min']), int(ranges['Year']['max']), int(ranges['Year']['median']), step=1)
    engine = st.number_input('Engine size', min_value=ranges['Engine Size']['min'], max_value=ranges['Engine Size']['max'], value=ranges['Engine Size']['median'], step=0.1)
with right:
    mileage = st.number_input('Mileage', min_value=int(ranges['Mileage']['min']), max_value=int(ranges['Mileage']['max']), value=int(ranges['Mileage']['median']), step=1)
    fuel = st.selectbox('Fuel type', opts['Fuel Type'])
    transmission = st.selectbox('Transmission', opts['Transmission'])
    condition = st.selectbox('Condition', opts['Condition'])
if st.button('Predict price', type='primary'):
    data = pd.DataFrame([{'Brand': brand, 'Model': model, 'Year': year, 'Engine Size': engine, 'Mileage': mileage, 'Fuel Type': fuel, 'Transmission': transmission, 'Condition': condition}])
    prediction = bundle['pipeline'].predict(data[bundle['features']])[0]
    st.metric('Estimated price', f'{prediction:,.2f}')
    st.caption('Estimate in the same units as the training dataset. Actual market prices may differ.')
with st.sidebar:
    st.header('Model information')
    m = bundle['metrics']
    st.write('Selected model:', m['model'])
    st.metric('Test R²', f"{m['R2']:.3f}")
    st.metric('Test MAE', f"{m['MAE']:,.2f}")
    st.caption('Metrics are calculated on a held-out test set.')
