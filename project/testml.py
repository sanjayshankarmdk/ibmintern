import pandas as pd
import joblib

# === 1. Load Saved Model and Scaler ===
model = joblib.load('fault_classifier_xgb.pkl')   # or your .pkl file name
scaler = joblib.load('scaler.pkl')

# === 2. Load New Test Data (must be in same format) ===
# Example: one new sample as dictionary (or use pd.read_csv if CSV)
new_data = pd.DataFrame([{
    'Voltage (V)': 0,
    'Current (A)': 0,
    'Power Load (MW)': 0,
    'Maintenance Status': 0,  # (e.g. 0 = No, 1 = Scheduled)
    'Component Health': 1,    # (e.g. 0 = Poor, 1 = Normal, 2 = Good)
    'Duration of Fault (hrs)': 0,
    'Down time (hrs)': 1.0,
    'Latitude': 34.0522,
    'Longitude': -118.2437
}])

# === 3. Scale Test Data ===
X_new_scaled = scaler.transform(new_data)

# === 4. Predict Using Loaded Model ===
predicted_label = model.predict(X_new_scaled)

# === 5. Convert Label Number to Actual Fault Type ===
# Use your original label encoder
from sklearn.preprocessing import LabelEncoder
encoder = LabelEncoder()
encoder.fit(['Line Breakage', 'Line-to-Line Fault', 'Three-Phase Fault'])  # list all fault types used

fault_type = encoder.inverse_transform(predicted_label)
print("✅ Predicted Fault Type:", fault_type[0])
