import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib

# Load your ECG dataset
data = pd.read_csv(r"D:\USER FILES PLS DONT DELETE\Downloads\archive (6)\MIT-BIH Arrhythmia Database.csv")

# Drop non-feature columns (keep only numeric features)
X = data.drop(columns=["record", "type"], errors="ignore")

# Create and fit scaler
scaler = StandardScaler()
scaler.fit(X)

# Save scaler
joblib.dump(scaler, "scaler.pkl")

print("✅ scaler.pkl created successfully!")
