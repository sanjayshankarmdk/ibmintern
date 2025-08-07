# === 1. Import Required Libraries ===
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import joblib

# === 2. Load Dataset ===
df = pd.read_csv("fault_data.csv")  # Make sure this matches your filename

# === 3. Extract Latitude and Longitude ===
df[['Latitude', 'Longitude']] = df["Fault Location (Latitude, Longitude)"]\
                                    .str.strip("()")\
                                    .str.split(",", expand=True).astype(float)
df.drop("Fault Location (Latitude, Longitude)", axis=1, inplace=True)

# === 4. Encode Categorical Features ===
le = LabelEncoder()
df["label"] = le.fit_transform(df["Fault Type"])  # target column
df["Weather Condition"] = le.fit_transform(df["Weather Condition"])
df["Maintenance Status"] = le.fit_transform(df["Maintenance Status"])
df["Component Health"] = le.fit_transform(df["Component Health"])

# === 5. Drop Unused and Weak Features ===
df.drop(['Fault ID', 'Fault Type', 'Temperature (°C)', 'Wind Speed (km/h)', 'Weather Condition'], axis=1, inplace=True)

# === 6. Define Features and Labels ===
X = df.drop("label", axis=1)
y = df["label"]

# === 7. Scale Features ===
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# === 8. Train/Test Split ===
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)

# === 9. Train XGBoost Classifier ===
model = XGBClassifier(n_estimators=200, random_state=42, eval_metric='mlogloss')
model.fit(X_train, y_train)

# === 10. Evaluate Model ===
y_pred = model.predict(X_test)
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred))
print("\n--- Confusion Matrix ---")
print(confusion_matrix(y_test, y_pred))

# === 11. Cross-validation Accuracy ===
cv_scores = cross_val_score(model, X_scaled, y, cv=5, scoring='accuracy')
print("\n--- Cross-Validation ---")
print("Scores:", cv_scores)
print("Average Accuracy:", np.mean(cv_scores))

# === 12. Feature Importance Plot ===
importances = model.feature_importances_
features = X.columns

plt.figure(figsize=(8, 5))
plt.barh(features, importances, color='skyblue')
plt.xlabel("Feature Importance")
plt.title("Feature Importance Ranking (XGBoost)")
plt.tight_layout()
plt.show()

# === 13. Save Model and Scaler ===
joblib.dump(model, "fault_classifier_xgb.pkl")
joblib.dump(scaler, "scaler.pkl")
print("\n✅ XGBoost model and scaler saved successfully.")
