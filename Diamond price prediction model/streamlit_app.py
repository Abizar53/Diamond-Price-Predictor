#!/usr/bin/env python
"""
Streamlit demo – Diamond price predictor

- Loads the RandomForest model saved as `rf_diamond_price.joblib`
- Accepts user input for all raw features
- Performs the exact same preprocessing that was used during training:
    * Ordinal encoding of cut / color / clarity
    * Feature engineering: volume, depth/table ratio, length/width ratio
- Returns the predicted price in US $

Run with:
    streamlit run streamlit_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import warnings

warnings.filterwarnings("ignore")

# -------------------------------------------------
# 0️⃣  Load the persisted model
# -------------------------------------------------
MODEL_PATH = "rf_diamond_price.joblib"
try:
    model = joblib.load(MODEL_PATH)
except FileNotFoundError:
    st.error(f"❗ Model file `{MODEL_PATH}` not found. Run `rf_diamond_model.py` first to create it.")
    st.stop()

# -------------------------------------------------
# 1️⃣  Define the categorical order (must match training)
# -------------------------------------------------
CUT_ORDER = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
COLOR_ORDER = ["J", "I", "H", "G", "F", "E", "D"]
CLARITY_ORDER = ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]

# Helper: map a category to its ordinal integer (same as OrdinalEncoder)
def ordinal_index(value, ordering):
    """Return the zero‑based index of `value` in `ordering`."""
    try:
        return ordering.index(value)
    except ValueError:
        return np.nan

st.title("💎 Diamond Price Predictor")
st.write(
    """
    This demo uses the Random Forest model you trained in the notebook.
    Adjust the sliders / drop‑downs below and click **Predict price** to see the estimated price in USD.
    """
)

# -------------------------------------------------
# 2️⃣  User inputs (raw features)
# -------------------------------------------------
col1, col2 = st.columns(2)

with col1:
    carat = st.slider("Carat", 0.2, 5.0, 0.5, 0.01)
    depth = st.slider("Depth (%)", 43.0, 79.0, 61.5, 0.1)
    table = st.slider("Table (%)", 43.0, 95.0, 57.0, 0.1)

with col2:
    x = st.slider("Length (mm – x)", 0.0, 10.8, 5.0, 0.01)
    y = st.slider("Width  (mm – y)", 0.0, 58.9, 5.0, 0.01)
    z = st.slider("Depth (mm – z)", 0.0, 31.8, 3.5, 0.01)

cut = st.selectbox("Cut", CUT_ORDER)
color = st.selectbox("Color", COLOR_ORDER)
clarity = st.selectbox("Clarity", CLARITY_ORDER)

# -------------------------------------------------
# 3️⃣  Build a DataFrame that mirrors the training layout
# -------------------------------------------------
cut_enc = ordinal_index(cut, CUT_ORDER)
color_enc = ordinal_index(color, COLOR_ORDER)
clarity_enc = ordinal_index(clarity, CLARITY_ORDER)

# Feature engineering (exactly as in training)
volume = x * y * z
depth_table_ratio = depth / table if table != 0 else 0.0
length_width_ratio = x / y if y != 0 else 0.0

feature_dict = {
    "carat": [carat],
    "cut": [cut_enc],
    "color": [color_enc],
    "clarity": [clarity_enc],
    "depth": [depth],
    "table": [table],
    "x": [x],
    "y": [y],
    "z": [z],
    "volume": [volume],
    "depth_table_ratio": [depth_table_ratio],
    "length_width_ratio": [length_width_ratio],
}

input_df = pd.DataFrame(feature_dict)

# -------------------------------------------------
# 4️⃣  Predict when the button is pressed
# -------------------------------------------------
if st.button("🔮 Predict price"):
    if input_df.isnull().any().any():
        st.error("❗ Invalid input – check the feature values.")
    else:
        pred_price = model.predict(input_df)[0]
        st.success(f"**Estimated price:** ${pred_price:,.2f}")

# -------------------------------------------------
# 5️⃣  (Optional) Show the input table that is sent to the model
# -------------------------------------------------
with st.expander("Show the feature vector sent to the model"):
    st.write(input_df)

st.caption(
    """
    *The model was trained on 46 532 clean diamond records, using the following features:
    `carat, cut (ordinal), color (ordinal), clarity (ordinal), depth, table, x, y, z, volume, depth_table_ratio, length_width_ratio`.
    No leakage column (`Unnamed: 0`) is present.
    """
)
