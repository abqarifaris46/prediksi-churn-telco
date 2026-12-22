"""Feature engineering bersama (dipakai saat training DAN di aplikasi Streamlit)."""
import numpy as np
import pandas as pd

SERVICE_COLS = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
                "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["TotalCharges"] = pd.to_numeric(d["TotalCharges"], errors="coerce")
    d["n_services"] = sum((d[c] == "Yes").astype(int) for c in SERVICE_COLS) \
        + (d["InternetService"] != "No").astype(int)
    d["avg_charge_per_month"] = d["TotalCharges"] / d["tenure"].replace(0, np.nan)
    d["charge_gap"] = d["MonthlyCharges"] - d["avg_charge_per_month"]
    d["tenure_group"] = pd.cut(d["tenure"], [-1, 12, 24, 48, 72],
                               labels=["0-12", "13-24", "25-48", "49-72"]).astype(str)
    d["autopay"] = d["PaymentMethod"].str.contains("automatic").astype(int)
    return d
