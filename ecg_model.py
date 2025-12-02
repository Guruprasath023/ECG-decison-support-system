import pandas as pd
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os

# === Load dataset ===
csv_path = r"D:\USER FILES PLS DONT DELETE\Downloads\archive (6)\MIT-BIH Arrhythmia Database.csv"
data = pd.read_csv(csv_path)

print("Dataset shape:", data.shape)
print("Columns:", data.columns)

# --- Step 1: Features (drop 'record' and 'type') ---
X = data.drop(columns=['record', 'type'])
feature_names = list(X.columns)  # Save feature order
X = X.values

# --- Step 2: Labels (the 'type' column) ---
y = data['type'].values

# Encode labels
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)

# One-hot encode
y = to_categorical(y)

# --- Step 3: Normalize features ---
scaler = StandardScaler()
X = scaler.fit_transform(X)

# --- Step 4: Train/test split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# === Build model ===
model = Sequential([
    Dense(256, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.4),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(y.shape[1], activation='softmax')  # output layer
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# === Callbacks for better accuracy ===
callbacks = [
    EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
    ModelCheckpoint("best_ecg_model.h5", save_best_only=True, monitor='val_accuracy', mode='max')
]

# === Train model ===
history = model.fit(
    X_train, y_train,
    epochs=100,           # 🔹 Increased epochs
    batch_size=64,
    validation_split=0.2,
    callbacks=callbacks,
    verbose=1
)

# === Evaluate ===
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"✅ Test Accuracy: {acc:.4f}")

# === Save final artifacts ===
model.save("ecg_model.h5")
joblib.dump(label_encoder, "label_encoder.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(feature_names, "feature_names.pkl")

print("✅ Final model saved as ecg_model.h5")
print("✅ Label encoder saved as label_encoder.pkl")
print("✅ Scaler saved as scaler.pkl")
print("✅ Feature names saved as feature_names.pkl")
