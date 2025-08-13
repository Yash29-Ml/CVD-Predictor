import pandas as pd
import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

df = pd.read_csv("framingham.csv")

df = df.drop(columns=["glucose", "education"])

median_cols = ['cigsPerDay', 'BPMeds', 'totChol', 'BMI', 'heartRate']
df[median_cols] = SimpleImputer(strategy='median').fit_transform(df[median_cols])

df = df.dropna()

features = ['male', 'age', 'currentSmoker', 'cigsPerDay',
            'BPMeds', 'prevalentStroke', 'prevalentHyp', 'diabetes',
            'totChol', 'sysBP', 'diaBP', 'BMI', 'heartRate']
X = df[features]
y = df['TenYearCHD']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = LogisticRegression(max_iter=1000, solver='liblinear', random_state=42)
model.fit(X_scaled, y)

with open("cvd_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("cvd_scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print(" Model and scaler saved successfully.")
