import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

df = pd.read_csv("data/tumor_data.csv")
df = df.drop(columns=["id", "Unnamed: 32"], errors="ignore")
df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})

X_new = df.drop(columns=["diagnosis"])
y_new = df["diagnosis"]

scaler = joblib.load("models/scaler.pkl")
X_new_scaled = scaler.transform(X_new)  
model = joblib.load("models/random_forest.pkl")

y_pred = model.predict(X_new_scaled)
y_prob = model.predict_proba(X_new_scaled)[:, 1]

print("\n Model results on new Kaggle data")
print(f"Accuracy:  {accuracy_score(y_new, y_pred):.4f}")
print(f"Precision: {precision_score(y_new, y_pred):.4f}")
print(f"Recall:    {recall_score(y_new, y_pred):.4f}")
print(f"F1 Score:  {f1_score(y_new, y_pred):.4f}")
print(f"ROC AUC:   {roc_auc_score(y_new, y_prob):.4f}")
