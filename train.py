"""CRISP-DM: EDA, preprocessing, feature engineering, modelling, tuning, evaluasi."""
import json, warnings, time
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns, joblib
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score, f1_score,
    precision_score, recall_score, accuracy_score, RocCurveDisplay, ConfusionMatrixDisplay,
    average_precision_score, precision_recall_curve)
from features import add_features
warnings.filterwarnings("ignore"); sns.set_theme(style="whitegrid")
import os; os.makedirs("figures", exist_ok=True); os.makedirs("models", exist_ok=True)
RS = 42; FIG = "figures/"; R = {}

# ---------- 1. Data understanding ----------
raw = pd.read_csv("data/Telco-Customer-Churn.csv")
R["shape"] = raw.shape
R["dup"] = int(raw.duplicated().sum())
tc = pd.to_numeric(raw["TotalCharges"], errors="coerce")
R["missing_totalcharges"] = int(tc.isna().sum())
R["churn_rate"] = float((raw.Churn == "Yes").mean())
R["churn_counts"] = raw.Churn.value_counts().to_dict()
num = ["tenure", "MonthlyCharges", "TotalCharges"]
d0 = raw.assign(TotalCharges=tc)
R["describe"] = d0[num].describe().round(2).to_dict()
# outlier IQR
out = {}
for c in num:
    q1, q3 = d0[c].quantile([.25, .75]); i = q3 - q1
    out[c] = int(((d0[c] < q1 - 1.5*i) | (d0[c] > q3 + 1.5*i)).sum())
R["outliers_iqr"] = out

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
sns.countplot(data=raw, x="Churn", ax=ax[0], palette=["#4C78A8", "#E45756"]); ax[0].set_title("Distribusi Kelas Churn")
for p in ax[0].patches: ax[0].annotate(int(p.get_height()), (p.get_x()+p.get_width()/2, p.get_height()), ha="center", va="bottom")
raw.groupby("Contract").Churn.apply(lambda s: (s=="Yes").mean()*100).plot.bar(ax=ax[1], color="#E45756", rot=0)
ax[1].set_title("Churn Rate per Jenis Kontrak (%)"); ax[1].set_ylabel("%")
plt.tight_layout(); plt.savefig(FIG+"eda_1_target_contract.png", dpi=150); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(13, 4))
for a, c in zip(ax, num):
    sns.boxplot(data=d0, x="Churn", y=c, ax=a, palette=["#4C78A8", "#E45756"]); a.set_title(f"{c} vs Churn")
plt.tight_layout(); plt.savefig(FIG+"eda_2_boxplot.png", dpi=150); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
sns.histplot(data=d0, x="tenure", hue="Churn", bins=30, ax=ax[0], multiple="stack"); ax[0].set_title("Distribusi Tenure")
raw.groupby("InternetService").Churn.apply(lambda s: (s=="Yes").mean()*100).plot.bar(ax=ax[1], color="#F58518", rot=0)
ax[1].set_title("Churn Rate per Layanan Internet (%)")
plt.tight_layout(); plt.savefig(FIG+"eda_3_tenure_internet.png", dpi=150); plt.close()

plt.figure(figsize=(5.5, 4.5))
cm_ = d0.assign(y=(d0.Churn=="Yes").astype(int))[num+["SeniorCitizen","y"]].corr()
sns.heatmap(cm_, annot=True, fmt=".2f", cmap="RdBu_r", center=0); plt.title("Korelasi Fitur Numerik")
plt.tight_layout(); plt.savefig(FIG+"eda_4_corr.png", dpi=150); plt.close()

# ---------- 2. Data preparation ----------
df = raw.drop(columns=["customerID"]).drop_duplicates()
y = (df.pop("Churn") == "Yes").astype(int)
X = add_features(df)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RS)
R["split"] = [len(Xtr), len(Xte)]
num_cols = ["tenure", "MonthlyCharges", "TotalCharges", "n_services", "avg_charge_per_month", "charge_gap"]
bin_cols = ["SeniorCitizen", "autopay"]
cat_cols = [c for c in Xtr.columns if c not in num_cols + bin_cols]
R["num_cols"], R["cat_cols"] = num_cols, cat_cols
prep = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), cat_cols),
    ("bin", "passthrough", bin_cols)])

# ---------- 3. Modelling + tuning ----------
cv = StratifiedKFold(5, shuffle=True, random_state=RS)
spaces = {
 "Logistic Regression": (LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RS),
     {"clf__C": [0.01, 0.1, 1, 10]}),
 "Decision Tree": (DecisionTreeClassifier(class_weight="balanced", random_state=RS),
     {"clf__max_depth": [3, 5, 7, 10], "clf__min_samples_leaf": [10, 30, 60]}),
 "Random Forest": (RandomForestClassifier(class_weight="balanced", random_state=RS, n_jobs=-1),
     {"clf__n_estimators": [200, 400], "clf__max_depth": [6, 10, None], "clf__min_samples_leaf": [3, 10]}),
 "Gradient Boosting": (GradientBoostingClassifier(random_state=RS),
     {"clf__n_estimators": [100, 200], "clf__learning_rate": [0.05, 0.1], "clf__max_depth": [2, 3]}),
}
res, fitted = [], {}
for name, (clf, grid) in spaces.items():
    t = time.time()
    pipe = Pipeline([("prep", prep), ("clf", clf)])
    # baseline (default, tanpa tuning)
    base = pipe.fit(Xtr, ytr)
    b_f1 = f1_score(yte, base.predict(Xte))
    gs = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv, n_jobs=-1, refit=True).fit(Xtr, ytr)
    m = gs.best_estimator_; fitted[name] = m
    p = m.predict_proba(Xte)[:, 1]; pr = (p >= .5).astype(int)
    if name == "Gradient Boosting":  # tidak punya class_weight -> pakai threshold yang dioptimalkan via CV-free PR curve di train
        pass
    res.append(dict(Model=name, BestParams={k.replace("clf__",""): v for k, v in gs.best_params_.items()},
        CV_AUC=round(gs.best_score_, 4), Accuracy=round(accuracy_score(yte, pr), 4),
        Precision=round(precision_score(yte, pr), 4), Recall=round(recall_score(yte, pr), 4),
        F1=round(f1_score(yte, pr), 4), ROC_AUC=round(roc_auc_score(yte, p), 4),
        PR_AUC=round(average_precision_score(yte, p), 4), F1_baseline=round(b_f1, 4), sec=round(time.time()-t, 1)))
    print(res[-1])
tab = pd.DataFrame(res); tab.to_csv("models/hasil_perbandingan.csv", index=False)
R["table"] = json.loads(tab.to_json(orient="records"))

# ---------- 4. Evaluation ----------
best_name = tab.sort_values("ROC_AUC", ascending=False).iloc[0].Model
R["best"] = best_name; best = fitted[best_name]
# threshold tuning pada data TRAIN (cross-val predictions) agar tidak bocor ke test
from sklearn.model_selection import cross_val_predict
oof = cross_val_predict(best, Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
ths = np.linspace(.15, .7, 56); f2 = []
from sklearn.metrics import fbeta_score
for t in ths: f2.append(fbeta_score(ytr, (oof >= t).astype(int), beta=2))
thr = float(ths[int(np.argmax(f2))]); R["threshold"] = round(thr, 2)
p = best.predict_proba(Xte)[:, 1]
for lbl, t in [("t05", .5), ("topt", thr)]:
    pr = (p >= t).astype(int)
    R[lbl] = dict(threshold=round(t, 2), acc=accuracy_score(yte, pr), prec=precision_score(yte, pr),
                  rec=recall_score(yte, pr), f1=f1_score(yte, pr), f2=fbeta_score(yte, pr, beta=2),
                  cm=confusion_matrix(yte, pr).tolist())
R["report_topt"] = classification_report(yte, (p >= thr).astype(int), target_names=["Bertahan", "Churn"])

fig, ax = plt.subplots(figsize=(6, 5))
for n, m in fitted.items(): RocCurveDisplay.from_estimator(m, Xte, yte, name=n, ax=ax)
ax.plot([0, 1], [0, 1], "k--", lw=1); ax.set_title("Kurva ROC (Data Uji)")
plt.tight_layout(); plt.savefig(FIG+"eval_1_roc.png", dpi=150); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for a, (lbl, t) in zip(ax, [("t05", .5), ("topt", thr)]):
    ConfusionMatrixDisplay.from_predictions(yte, (p >= t).astype(int), display_labels=["Bertahan", "Churn"], ax=a, cmap="Blues", colorbar=False)
    a.set_title(f"{best_name}\nthreshold = {t:.2f}"); a.grid(False)
plt.tight_layout(); plt.savefig(FIG+"eval_2_confusion.png", dpi=150); plt.close()

plt.figure(figsize=(7, 4)); x = np.arange(len(tab)); w = .2
for i, mt in enumerate(["Recall", "Precision", "F1", "ROC_AUC"]): plt.bar(x+i*w, tab[mt], w, label=mt)
plt.xticks(x+1.5*w, tab.Model, rotation=12); plt.ylim(0, 1); plt.legend(ncol=4, fontsize=8); plt.title("Perbandingan Model (Data Uji)")
plt.tight_layout(); plt.savefig(FIG+"eval_3_compare.png", dpi=150); plt.close()

# feature importance: permutation (model-agnostik) pada data uji
from sklearn.inspection import permutation_importance
pi = permutation_importance(best, Xte, yte, scoring="roc_auc", n_repeats=8, random_state=RS, n_jobs=-1)
imp = pd.Series(pi.importances_mean, index=Xte.columns).sort_values(ascending=False)
R["importance"] = imp.head(8).round(4).to_dict()
plt.figure(figsize=(7, 4)); imp.head(10)[::-1].plot.barh(color="#4C78A8")
plt.title("Permutation Importance (penurunan ROC-AUC)"); plt.tight_layout(); plt.savefig(FIG+"eval_4_importance.png", dpi=150); plt.close()

# ---------- 5. Simpan model untuk deployment ----------
raw_cols = [c for c in raw.columns if c not in ("customerID", "Churn")]
joblib.dump({"model": best, "threshold": thr, "raw_cols": raw_cols, "name": best_name,
             "metrics": R["topt"]}, "models/best_model.joblib")
json.dump(R, open("models/results.json", "w"), indent=2, default=str)
print(json.dumps({k: R[k] for k in ["best","threshold","t05","topt","outliers_iqr","importance"]}, indent=1, default=str))
