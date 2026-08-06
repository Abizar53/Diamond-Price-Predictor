#!/usr/bin/env python
"""
Streamlit demo – Diamond price predictor with Groq LLM chatbot

- Loads the RandomForest model saved as `rf_diamond_price.joblib`
- Accepts user input for all raw features
- Performs the exact same preprocessing that was used during training:
    * Ordinal encoding of cut / color / clarity
    * Feature engineering: volume, depth/table ratio, length/width ratio
- Returns the predicted price in US $
- Adds a side‑bar chat UI powered by a Groq LLM (plain Q&A only)

Run with:
    streamlit run streamlit_app_with_chatbot.py
"""
import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import warnings

# -------------------------------------------------
# 0️⃣  Load environment variables for Groq API
# -------------------------------------------------
from dotenv import load_dotenv
load_dotenv()   # reads .env into os.environ

# -------------------------------------------------
# 1️⃣  Imports for Groq client and optional chat UI component
# -------------------------------------------------
from groq import Groq
# Uncomment the following line if you prefer the external component
# from streamlit_chat import message as chat_message

warnings.filterwarnings("ignore")

# -------------------------------------------------
# 2️⃣  Groq helper – send messages and receive a reply
# -------------------------------------------------
def grok_chat(messages: list[dict]) -> str:
    """
    Send a list of message dicts (role, content) to Groq and return the assistant reply.
    The model name is read from the environment; fallback to a default placeholder.
    """
    api_key = os.getenv("GROK_API_KEY")
    model_name = os.getenv("GROK_MODEL_NAME") or "grok-llama3-8b-8192"  # placeholder
    if not api_key:
        st.error("GROK_API_KEY not set. Please add it to .env.")
        return "❗️ API key missing."

    client = Groq(api_key=api_key)

    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature=0.7,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        st.error(f"Error contacting Groq: {e}")
        return "⚠️ Unable to get a response."

# -------------------------------------------------
# 3️⃣  Load the persisted RandomForest model
# -------------------------------------------------
MODEL_PATH = "rf_diamond_price.joblib"
try:
    model = joblib.load(MODEL_PATH)
except FileNotFoundError:
    st.error(f"❗ Model file `{MODEL_PATH}` not found. Run `rf_diamond_model.py` first to create it.")
    st.stop()

# -------------------------------------------------
# 4️⃣  Define categorical orders (must match training)
# -------------------------------------------------
CUT_ORDER = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
COLOR_ORDER = ["J", "I", "H", "G", "F", "E", "D"]
CLARITY_ORDER = ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]

def ordinal_index(value, ordering):
    """Return the zero‑based index of `value` in `ordering`."""
    try:
        return ordering.index(value)
    except ValueError:
        return np.nan

# -------------------------------------------------
# 5️⃣  Sidebar – Groq Chatbot UI
# -------------------------------------------------
st.sidebar.title("💬 Groq Chatbot")
if "messages" not in st.session_state:
    # Initialise conversation with a system prompt (optional)
    st.session_state.messages = [
        {"role": "system", "content": "You are a helpful assistant for diamond‑price queries."}
    ]

# Input field – falls back to `st.text_input` if `st.chat_input` is unavailable
user_input = st.sidebar.text_input("Your question", key="chat_input")
if user_input:
    # Append the user's message to the conversation history
    st.session_state.messages.append({"role": "user", "content": user_input})

    # Query Groq and get a reply
    with st.spinner("Thinking…"):
        assistant_reply = grok_chat(st.session_state.messages)

    # Append assistant reply
    st.session_state.messages.append({"role": "assistant", "content": assistant_reply})

# Display conversation history
for msg in st.session_state.messages:
    if msg["role"] == "assistant":
        # Native Streamlit chat component (available in Streamlit >=1.28)
        st.sidebar.chat_message("assistant").write(msg["content"])  # type: ignore
    elif msg["role"] == "user":
        st.sidebar.chat_message("human").write(msg["content"])  # type: ignore
    # System messages are hidden from the UI

# Optional: Reset conversation button
if st.sidebar.button("Reset conversation"):
    st.session_state.messages = [
        {"role": "system", "content": "You are a helpful assistant for diamond‑price queries."}
    ]
    # st.experimental_rerun()  # removed – Streamlit will auto‑refresh

# -------------------------------------------------
# 6️⃣  Main app UI – Diamond price predictor
# -------------------------------------------------
st.title("💎 Diamond Price Predictor")
st.write(
    """
    This demo uses the Random Forest model you trained in the notebook.
    Adjust the sliders / drop‑downs below and click **Predict price** to see the estimated price in USD.
    """
)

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
# 7️⃣  Build the feature DataFrame (same as training)
# -------------------------------------------------
cut_enc = ordinal_index(cut, CUT_ORDER)
color_enc = ordinal_index(color, COLOR_ORDER)
clarity_enc = ordinal_index(clarity, CLARITY_ORDER)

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
# 8️⃣  Predict price when the button is pressed
# -------------------------------------------------
if st.button("🔮 Predict price"):
    if input_df.isnull().any().any():
        st.error("❗ Invalid input – check the feature values.")
    else:
        pred_price = model.predict(input_df)[0]
        st.success(f"**Estimated price:** ${pred_price:,.2f}")

# -------------------------------------------------
# 9️⃣  Optional: show the feature vector that was sent to the model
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
