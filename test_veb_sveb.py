import pandas as pd
import numpy as np
import joblib
import os

# Load feature names used in the model
feature_names = joblib.load("feature_names.pkl")

# Create two example rows: one VEB, one SVEB
# For simplicity, we use random numbers; in practice, you would use real ECG features
veb_example = np.round(np.random.rand(len(feature_names)), 3)
sveb_example = np.round(np.random.rand(len(feature_names)), 3)

# Combine into a DataFrame
df_examples = pd.DataFrame([veb_example, sveb_example], columns=feature_names)

# Optional: Add labels column for reference (not used by model)
df_examples["true_label"] = ["VEB", "SVEB"]

# Save CSV
csv_path = r"D:\ecg-decision-support\test_input_ecg.csv"
df_examples.to_csv(csv_path, index=False)

print(f"✅ Test CSV created with VEB and SVEB examples: {csv_path}")
