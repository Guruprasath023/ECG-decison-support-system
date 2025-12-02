import pandas as pd
import joblib
import tensorflow as tf

# Load scaler and model
scaler = joblib.load("scaler.pkl")
model = tf.keras.models.load_model("ecg_model.h5")

# Load test CSV
test_path = r"C:\Users\GURUPRASATH\OneDrive\Desktop\test_samples.csv"
test_df = pd.read_csv(test_path)
# Keep true labels separately (for checking accuracy later)
true_labels = test_df["type"].values  

# Drop non-feature columns
X_test = test_df.drop(columns=["record", "type"])

# Scale
X_test_scaled = scaler.transform(X_test)

# Predict
predictions = model.predict(X_test_scaled)
predicted_classes = predictions.argmax(axis=1)


class_labels = {0:"Normal", 1:"VEB", 2:"SVEB", 3:"Fusion Beat"}
results = [class_labels.get(int(i), "Unknown") for i in predicted_classes]

# Show side by side
for rec, true, pred in zip(test_df["record"], true_labels, results):
    print(f"{rec}: True={true}, Predicted={pred}")
