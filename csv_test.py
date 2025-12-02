import pandas as pd
import numpy as np
import joblib

# Load the saved feature names from training
feature_names = joblib.load("feature_names.pkl")

# Generate 1 row of random input (values between 0 and 1)
test_data = pd.DataFrame([np.round(np.random.rand(len(feature_names)), 3)], 
                         columns=feature_names)

# Save to CSV
test_data.to_csv("test_input_ecg.csv", index=False)

print("✅ Test CSV created: test_input_ecg.csv")
