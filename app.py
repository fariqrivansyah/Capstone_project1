import streamlit as st
import pandas as pd
import pickle
import numpy as np

# ===============================
# LOAD MODEL & ARTIFACT
# ===============================
model = pickle.load(open("model_rf.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
MODEL_FEATURES = pickle.load(open("model_features.pkl", "rb"))

st.set_page_config(
    page_title="Aplikasi Credit Scoring",
    page_icon="💳",
    layout="centered"
)

st.title("💳 Prediksi Risiko Kredit Nasabah")
st.write(
    "Aplikasi ini memprediksi **Risiko Kredit** menggunakan "
    "**Random Forest Classifier** berdasarkan data pemohon."
)

# ===============================
# INPUT USER
# ===============================
st.header("📥 Input Data Nasabah")

age = st.slider("Umur", 18, 75, 30)
sex = st.selectbox("Jenis Kelamin", ["male", "female"])
job = st.selectbox("Jenis Pekerjaan (Job)", [0, 1, 2, 3])
housing = st.selectbox("Status Rumah", ["own", "rent", "free"])
saving = st.selectbox(
    "Saving Accounts",
    ["little", "moderate", "quite rich", "rich", "unknown"]
)
checking = st.selectbox(
    "Checking Account",
    ["little", "moderate", "rich", "unknown"]
)
credit_amount = st.number_input(
    "Jumlah Kredit", min_value=250, max_value=20000, value=3000
)
duration = st.slider("Durasi Kredit (bulan)", 4, 72, 24)
purpose = st.selectbox(
    "Tujuan Kredit",
    [
        "radio/TV", "education", "furniture/equipment", "car",
        "business", "domestic appliances", "repairs", "vacation/others"
    ]
)

# ===============================
# PREDIKSI
# ===============================
if st.button("🔍 Prediksi Risiko Kredit"):
    # DataFrame input
    input_df = pd.DataFrame([{
        "Age": age,
        "Sex": sex,
        "Job": job,
        "Housing": housing,
        "Saving accounts": saving,
        "Checking account": checking,
        "Credit amount": credit_amount,
        "Duration": duration,
        "Purpose": purpose
    }])

    # One-Hot Encoding
    input_encoded = pd.get_dummies(input_df)

    # Samakan fitur dengan training
    input_encoded = input_encoded.reindex(
        columns=MODEL_FEATURES,
        fill_value=0
    )

    # Scaling
    input_scaled = scaler.transform(input_encoded)

    # Prediksi
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)

    prob_good = probability[0][list(model.classes_).index("good")]
    prob_bad = probability[0][list(model.classes_).index("bad")]

    # ===============================
    # OUTPUT
    # ===============================
    st.subheader("📊 Hasil Prediksi")

    if prediction == "good":
        st.success("✅ **Risiko Kredit: GOOD (Layak)**")
    else:
        st.error("❌ **Risiko Kredit: BAD (Tidak Layak)**")

    st.write("### Probabilitas:")
    st.write(f"- Good Credit : **{prob_good:.2%}**")
    st.write(f"- Bad Credit  : **{prob_bad:.2%}**")

    st.caption("Model: Random Forest Classifier")
