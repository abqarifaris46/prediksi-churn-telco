"""Aplikasi Streamlit - Prediksi Churn Pelanggan Telekomunikasi.
Jalankan:  streamlit run app.py
"""
import joblib, pandas as pd, streamlit as st
from features import add_features

st.set_page_config(page_title="Prediksi Churn Pelanggan", page_icon="📉", layout="wide")

@st.cache_resource
def load():
    return joblib.load("models/best_model.joblib")

art = load(); model = art["model"]
st.title("📉 Prediksi Churn Pelanggan Telekomunikasi")
st.caption(f"Model: **{art['name']}** · Dataset: Telco Customer Churn (IBM/Kaggle) · Metodologi: CRISP-DM")

with st.sidebar:
    st.header("Pengaturan")
    thr = st.slider("Threshold churn", 0.10, 0.90, float(art["threshold"]), 0.01,
                    help="Makin rendah = makin sensitif menangkap pelanggan berisiko (recall naik, precision turun).")
    st.markdown(f"Threshold optimal (F2 pada CV): **{art['threshold']:.2f}**")

yn = ["Yes", "No"]
c1, c2, c3 = st.columns(3)
with c1:
    st.subheader("Profil")
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Ya" if x else "Tidak")
    partner = st.selectbox("Partner", yn); dependents = st.selectbox("Dependents", yn)
    tenure = st.number_input("Tenure (bulan)", 0, 72, 12)
with c2:
    st.subheader("Layanan")
    phone = st.selectbox("Phone Service", yn)
    multi = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
    inet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    opts = ["Yes", "No", "No internet service"]
    sec = st.selectbox("Online Security", opts); bak = st.selectbox("Online Backup", opts)
    dev = st.selectbox("Device Protection", opts); tech = st.selectbox("Tech Support", opts)
    stv = st.selectbox("Streaming TV", opts); smv = st.selectbox("Streaming Movies", opts)
with c3:
    st.subheader("Kontrak & Tagihan")
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless Billing", yn)
    pay = st.selectbox("Payment Method", ["Electronic check", "Mailed check",
                                           "Bank transfer (automatic)", "Credit card (automatic)"])
    monthly = st.number_input("Monthly Charges", 0.0, 200.0, 70.0, 0.5)
    total = st.number_input("Total Charges", 0.0, 10000.0, float(monthly * tenure), 10.0)

if st.button("🔍 Prediksi", type="primary"):
    row = pd.DataFrame([dict(gender=gender, SeniorCitizen=senior, Partner=partner, Dependents=dependents,
        tenure=tenure, PhoneService=phone, MultipleLines=multi, InternetService=inet, OnlineSecurity=sec,
        OnlineBackup=bak, DeviceProtection=dev, TechSupport=tech, StreamingTV=stv, StreamingMovies=smv,
        Contract=contract, PaperlessBilling=paperless, PaymentMethod=pay, MonthlyCharges=monthly,
        TotalCharges=total if tenure > 0 else None)])[art["raw_cols"]]
    p = float(model.predict_proba(add_features(row))[:, 1][0])
    a, b = st.columns([1, 2])
    a.metric("Probabilitas churn", f"{p:.1%}")
    b.progress(min(p, 1.0))
    if p >= thr:
        st.error("⚠️ **Berisiko CHURN** — prioritaskan retensi (mis. tawarkan kontrak tahunan, bundling TechSupport/OnlineSecurity, auto-pay).")
    else:
        st.success("✅ **Kemungkinan bertahan** — risiko churn di bawah threshold.")
    with st.expander("Data input (setelah feature engineering)"):
        st.dataframe(add_features(row).T.rename(columns={0: "nilai"}).astype(str))

with st.expander("Performa model (data uji)"):
    m = art["metrics"]
    st.write(pd.DataFrame({"Metrik": ["Accuracy", "Precision", "Recall", "F1", "F2"],
                           "Nilai": [m["acc"], m["prec"], m["rec"], m["f1"], m["f2"]]}).round(3))
