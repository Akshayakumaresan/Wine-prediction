
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# File paths
BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "wine_quality_model.pkl"
DATA_PATH = BASE_DIR / "winequality-red.csv"

# Page configuration
st.set_page_config(
    page_title="Wine Quality Prediction",
    page_icon="🍷",
    layout="centered"
)

# Load model
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH, sep=";")

df = load_data()

# Application title
st.title("🍷 Wine Quality Prediction")
st.write(
    "Predict the quality of red wine using its physicochemical properties."
)

st.divider()

st.subheader("Enter Wine Characteristics")

# Get feature names from dataset
feature_columns = [col for col in df.columns if col != "quality"]

# Input fields
user_inputs = {}

col1, col2 = st.columns(2)

for i, feature in enumerate(feature_columns):
    min_value = float(df[feature].min())
    max_value = float(df[feature].max())
    default_value = float(df[feature].median())

    with (col1 if i % 2 == 0 else col2):
        user_inputs[feature] = st.number_input(
            feature.replace("_", " ").title(),
            min_value=min_value,
            max_value=max_value,
            value=default_value,
            format="%.4f"
        )

# Prediction button
if st.button("Predict Wine Quality", type="primary"):
    input_df = pd.DataFrame([user_inputs])

    try:
        prediction = model.predict(input_df)[0]

        st.success("Prediction Completed!")

        st.metric(
            label="Predicted Wine Quality",
            value=f"{prediction:.2f} / 10"
        )

        if prediction >= 7:
            st.write("🌟 Excellent Quality Wine")
        elif prediction >= 6:
            st.write("👍 Good Quality Wine")
        elif prediction >= 5:
            st.write("🙂 Average Quality Wine")
        else:
            st.write("⚠️ Lower Quality Wine")

    except Exception as e:
        st.error(f"Prediction error: {e}")

st.divider()
st.caption("Wine Quality Prediction | Machine Learning Project")
