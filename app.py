import streamlit as st
import pandas as pd
import joblib
import numpy as np

# ----------------------------------------------------
# 1. Page Configuration & Model Loading
# ----------------------------------------------------
st.set_page_config(page_title="Soft Sensor Dashboard", layout="wide")

@st.cache_resource # This ensures the model only loads once, keeping the app fast
def load_model():
    return joblib.load('xgboost_soft_sensor_tuned.pkl')

try:
    model = load_model()
except FileNotFoundError:
    st.error("Error: 'xgboost_soft_sensor_tuned.pkl' not found. Please ensure it is in the same folder as app.py")
    st.stop()

# ----------------------------------------------------
# 2. UI Layout: Header
# ----------------------------------------------------
st.title("🏭 Distillation Column Soft Sensor")
st.markdown("""
This dashboard provides **real-time inference** of top distillate purity ($x_D$). 
Adjust the live physical sensors in the sidebar to simulate plant conditions and observe the AI prediction.
""")
st.divider()

# ----------------------------------------------------
# 3. UI Layout: Sidebar for Sensor Inputs
# ----------------------------------------------------
st.sidebar.header("Live Sensor Feeds")
st.sidebar.markdown("*(Simulate DCS Inputs here)*")

# Sliders for the 6 main physical sensors
feed_flow = st.sidebar.slider("Feed Flow (L/min)", min_value=80.0, max_value=120.0, value=100.0, step=0.5)
feed_temp = st.sidebar.slider("Feed Temp (°C)", min_value=70.0, max_value=90.0, value=80.0, step=0.1)
reflux = st.sidebar.slider("Reflux Ratio", min_value=1.0, max_value=5.0, value=2.5, step=0.1)
top_temp = st.sidebar.slider("Top Stage Temp (°C)", min_value=70.0, max_value=85.0, value=78.0, step=0.1)
bot_temp = st.sidebar.slider("Bottom Stage Temp (°C)", min_value=105.0, max_value=120.0, value=110.0, step=0.1)
reb_duty = st.sidebar.slider("Reboiler Duty (kW)", min_value=400.0, max_value=600.0, value=500.0, step=10.0)

# ----------------------------------------------------
# 4. Data Processing (The "Lag" Engine)
# ----------------------------------------------------
# The model requires 36 features (6 sensors + 5 minutes of lags).
# For this interactive demo, we will assume the column has been at steady-state 
# for the last 5 minutes, meaning the lag values equal the current slider values.

# ----------------------------------------------------
# 4. Data Processing (The "Lag" Engine)
# ----------------------------------------------------
# The model requires 36 features. Let's ask the model EXACTLY what it expects.
# ----------------------------------------------------
# 4. Data Processing (The "Lag" Engine)
# ----------------------------------------------------
expected_features = model.get_booster().feature_names

base_features = {
    'Feed_Flow_Lmin': feed_flow,
    'Feed_Temp_C': feed_temp,
    'Reflux_Ratio': reflux,
    'Top_Temp_C': top_temp,
    'Bottom_Temp_C': bot_temp,
    'Reboiler_Duty_kW': reb_duty
}

# --- NEW: Transient Simulation Toggle ---
st.sidebar.divider()
st.sidebar.subheader("Dynamic Testing")
steady_state = st.sidebar.checkbox("Assume Steady-State (Lags = Current)", value=True)

data = {}
if steady_state:
    # How it was working before (Steady State)
    for col, val in base_features.items():
        data[col] = val
        for i in range(1, 6):
            data[f'{col}_lag_{i}'] = val
else:
    # TRANSIENT MODE: The sliders control the CURRENT value, 
    # but the history (lags) are held at standard nominal operating conditions.
    nominal_conditions = {
        'Feed_Flow_Lmin': 100.0,
        'Feed_Temp_C': 80.0,
        'Reflux_Ratio': 2.5,
        'Top_Temp_C': 78.0,
        'Bottom_Temp_C': 110.0,
        'Reboiler_Duty_kW': 500.0
    }
    for col, val in base_features.items():
        data[col] = val # Current slider value
        for i in range(1, 6):
            # History is stuck at the nominal "normal" conditions
            data[f'{col}_lag_{i}'] = nominal_conditions[col] 

input_df = pd.DataFrame([data])

try:
    input_df = input_df[expected_features]
except KeyError as e:
    st.error(f"🚨 Naming Mismatch Error! The model is expecting a column that Streamlit isn't generating.")
    st.stop()

# ----------------------------------------------------
# 5. Prediction & Display
# ----------------------------------------------------
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Current Prediction")
    if st.button("Predict Purity ($x_D$)", type="primary"):
        # Make prediction
        prediction = model.predict(input_df)[0]
        
        # Display the result prominently
        st.metric(label="Predicted Mole Fraction", value=f"{prediction:.4f}")
        
        # Add visual alarms based on specification limits
        if prediction >= 0.95:
            st.success("✅ **Status: ON SPEC** - Purity is above 95% minimum requirement.")
        elif prediction >= 0.90:
            st.warning("⚠️ **Status: MARGINAL** - Purity is dropping. Consider increasing reflux.")
        else:
            st.error("🚨 **Status: OFF SPEC** - Purity critical. Column upset detected.")

with col2:
    st.subheader("Sensor Input Summary")
    st.dataframe(pd.DataFrame([base_features]))