import streamlit as st
import pandas as pd
import joblib

# Load trained model + feature names
@st.cache_resource
def load_model():
    obj = joblib.load("fraud_model.pkl")   # load saved model
    if isinstance(obj, tuple):             # if (model, feature_names) was saved
        return obj
    else:                                  # only model was saved
        return obj, None

model, feature_names = load_model()

st.title("💳 Fraud Detection App")

uploaded_file = st.file_uploader("Upload a CSV with transaction data", type=["csv"])

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    st.write("### Preview of uploaded data")
    st.dataframe(data.head())

    # ✅ Drop target column if present
    if "Class" in data.columns:
        data = data.drop(columns=["Class"])

    try:
        # ✅ Apply one-hot encoding to categorical columns
        data = pd.get_dummies(data)

        # ✅ Align uploaded data with training features
        if feature_names is not None:
            data = data.reindex(columns=feature_names, fill_value=0)

        # ✅ Make predictions
        preds = model.predict(data)
        probs = model.predict_proba(data)[:, 1]

        st.write("### Predictions")
        results = pd.DataFrame({
            "Prediction": preds,
            "Fraud Probability": probs
        })
        st.dataframe(results)

    except Exception as e:
        st.error(f"Error making predictions: {e}")
else:
    st.info("Please upload a CSV file to get started.")

