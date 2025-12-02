import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
import joblib

# Load model and label encoder
model = load_model("ecg_model.h5")
label_encoder = joblib.load("label_encoder.pkl")

# === Example: Load one ECG record from the dataset ===
csv_path = r"D:\USER FILES PLS DONT DELETE\Downloads\archive (6)\MIT-BIH Arrhythmia Database.csv"
data = pd.read_csv(csv_path)

# Drop non-numeric columns
X = data.drop(columns=['record', 'type']).values

# Take the first row for testing
sample = X[0].reshape(1, -1)

# Predict
pred = model.predict(sample)
pred_class = np.argmax(pred, axis=1)
pred_label = label_encoder.inverse_transform(pred_class)

print("Predicted class:", pred_label[0])
