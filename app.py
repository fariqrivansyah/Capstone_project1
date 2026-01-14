from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load model & scaler
lr_model = joblib.load('logistic_regression_model.pkl')
xgb_model = joblib.load('xgboost_model.pkl')
scaler = joblib.load('scaler.pkl')

THRESHOLD = 0.35  # threshold medis (prioritas recall)

# Metadata fitur (label Indonesia + opsi dropdown)
features = [
    {"name": "HighBP", "label": "Tekanan Darah Tinggi", "type": "binary"},
    {"name": "HighChol", "label": "Kolesterol Tinggi", "type": "binary"},
    {"name": "CholCheck", "label": "Pernah Cek Kolesterol", "type": "binary"},
    {"name": "BMI", "label": "BMI", "type": "number"},
    {"name": "Smoker", "label": "Perokok", "type": "binary"},
    {"name": "Stroke", "label": "Pernah Stroke", "type": "binary"},
    {"name": "Diabetes", "label": "Diabetes", "type": "binary"},
    {"name": "PhysActivity", "label": "Aktivitas Fisik", "type": "binary"},
    {"name": "Fruits", "label": "Konsumsi Buah", "type": "binary"},
    {"name": "Veggies", "label": "Konsumsi Sayur", "type": "binary"},
    {"name": "HvyAlcoholConsump", "label": "Alkohol Berlebihan", "type": "binary"},
    {"name": "AnyHealthcare", "label": "Punya Akses Kesehatan", "type": "binary"},
    {"name": "NoDocbcCost", "label": "Tidak ke Dokter karena Biaya", "type": "binary"},
    {"name": "GenHlth", "label": "Kesehatan Umum (1–5)", "type": "number"},
    {"name": "MentHlth", "label": "Hari Mental Tidak Sehat (0–30)", "type": "number"},
    {"name": "PhysHlth", "label": "Hari Fisik Tidak Sehat (0–30)", "type": "number"},
    {"name": "DiffWalk", "label": "Kesulitan Berjalan", "type": "binary"},
    {"name": "Sex", "label": "Jenis Kelamin", "type": "sex"},
    {"name": "Age", "label": "Kelompok Usia (1–13)", "type": "number"},
    {"name": "Education", "label": "Pendidikan (1–6)", "type": "number"},
    {"name": "Income", "label": "Pendapatan (1–8)", "type": "number"}
]

@app.route('/', methods=['GET', 'POST'])
def index():
    result = None

    if request.method == 'POST':
        input_data = []

        for f in features:
            input_data.append(float(request.form[f["name"]]))

        X = np.array(input_data).reshape(1, -1)

        # Logistic Regression
        X_scaled = scaler.transform(X)
        prob_lr = lr_model.predict_proba(X_scaled)[0][1]
        pred_lr = 1 if prob_lr >= THRESHOLD else 0

        # XGBoost
        prob_xgb = xgb_model.predict_proba(X)[0][1]
        pred_xgb = 1 if prob_xgb >= THRESHOLD else 0

        result = {
            "lr_prob": round(prob_lr * 100, 2),
            "xgb_prob": round(prob_xgb * 100, 2),
            "lr_label": "BERISIKO" if pred_lr == 1 else "TIDAK BERISIKO",
            "xgb_label": "BERISIKO" if pred_xgb == 1 else "TIDAK BERISIKO"
        }

    return render_template("index.html", features=features, result=result)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
