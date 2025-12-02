import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
import joblib
import os
try:
    model = load_model("ecg_model.h5")
    label_encoder = joblib.load("label_encoder.pkl")
    scaler = joblib.load("scaler.pkl")
    feature_names = joblib.load("feature_names.pkl")
    print("✅ Model and preprocessing tools loaded.")
except Exception as e:
    print("❌ Failed to load model or preprocessing tools:", e)
    exit()
def predict_ecg(input_data):
    df = pd.DataFrame([input_data], columns=feature_names)
    X_scaled = scaler.transform(df)
    preds = model.predict(X_scaled)
    predicted_class = np.argmax(preds, axis=1)[0]
    predicted_label = label_encoder.inverse_transform([predicted_class])[0]
    return predicted_label
choice = input("Enter 1 to provide CSV file, 2 to enter values manually: ").strip()

if choice == "1":
    csv_path = input("Enter CSV file path: ").strip().replace('"', "")
    
    if not os.path.exists(csv_path):
        
        print("❌ File not found!")
    else:
        test_data = pd.read_csv(csv_path)
        missing_cols = [f for f in feature_names if f not in test_data.columns]
        if missing_cols:
            print(f"❌ Missing features in CSV: {missing_cols}")
            exit()
        test_data = test_data[feature_names]
        X_scaled = scaler.transform(test_data)
        preds = model.predict(X_scaled)
        predicted_classes = np.argmax(preds, axis=1)
        predicted_labels = label_encoder.inverse_transform(predicted_classes)

        print("\n=== Predictions from CSV ===")
        for i, lbl in enumerate(predicted_labels):
            print(f"Sample {i+1}: {lbl}")

elif choice == "2":
    print("\nEnter values for each feature:")
    manual_input = []
    for feat in feature_names:
        while True:
            try:
                val = float(input(f"{feat}: "))
                manual_input.append(val)
                break
            except ValueError:
                print("❌ Invalid input! Enter a numeric value.")

    result = predict_ecg(manual_input)
    print("\n=== Prediction Result ===")
    print("Predicted ECG Type:", result)

else:
    print("❌ Invalid choice. Please restart.")
