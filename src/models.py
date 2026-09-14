import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

# Load dataset
data = pd.read_csv(r'D:\Predictice\agrotech-smartcrop-advisor\data\Crop_Recommendation.csv')

# Encode the target crop labels
label_encoder = LabelEncoder()
data['label_encoded'] = label_encoder.fit_transform(data['Crop'])

# Select features
features = ['Nitrogen', 'Phosphorus', 'Potassium', 'Temperature', 'Humidity', 'pH_Value', 'Rainfall']
X = data[features]
y = data['label_encoded']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Data preprocessing completed.")

# Train the model
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train_scaled, y_train)

# Predictions and evaluation
y_pred = rf.predict(X_test_scaled)
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Accuracy:", accuracy_score(y_test, y_pred))

# Save model, scaler, and label encoder
os.makedirs('models', exist_ok=True)
joblib.dump(rf, 'models/random_forest_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(label_encoder, 'models/label_encoder.pkl')

print("Model, scaler, and label encoder saved in 'models/' directory.")

# For interpretability: map predicted labels back to crop names
predicted_crops = label_encoder.inverse_transform(y_pred)
print("Sample crop predictions:", predicted_crops[:10])
