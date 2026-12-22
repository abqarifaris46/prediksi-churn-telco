# Prediksi Churn Pelanggan Telco (CRISP-DM)
1. `pip install -r requirements.txt`
2. `python train.py`   → EDA, tuning 4 model, simpan `models/best_model.joblib` + `figures/`
3. `python make_report.py` / `node make_slides.js` → laporan & slide
4. `streamlit run app.py` → aplikasi deployment
Dataset: data/Telco-Customer-Churn.csv (IBM / Kaggle "blastchar/telco-customer-churn")
