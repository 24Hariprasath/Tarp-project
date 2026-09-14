import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# Load dataset
data = pd.read_csv(r'D:\Predictice\agrotech-smartcrop-advisor\data\Crop_Recommendation.csv')

# Encode target labels
label_encoder = LabelEncoder()
data['label_encoded'] = label_encoder.fit_transform(data['Crop'])

# Select features
features = ['Nitrogen', 'Phosphorus', 'Potassium', 'Temperature', 'Humidity', 'pH_Value', 'Rainfall']
X = data[features]
y = data['label_encoded']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale features (IMPORTANT for SVM)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Training SVM Model...")
print("="*60)

# Train SVM with RBF kernel (most common for agricultural data)
svm_model = SVC(kernel='rbf', C=10, gamma='scale', random_state=42, probability=True)
svm_model.fit(X_train_scaled, y_train)

# Make predictions
y_pred = svm_model.predict(X_test_scaled)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\nSVM Model Accuracy: {accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

# Save SVM model
with open('svm_model.pkl', 'wb') as f:
    pickle.dump(svm_model, f)
print("\nSVM model saved as 'svm_model.pkl'")

# Note: scaler and label_encoder are the same as Random Forest
# If you don't have them saved, save them here too
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
with open('label_encoder.pkl', 'wb') as f:
    pickle.dump(label_encoder, f)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
crop_labels = label_encoder.inverse_transform(sorted(set(y_test)))

plt.figure(figsize=(14, 12))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', 
            xticklabels=crop_labels, yticklabels=crop_labels)
plt.xlabel('Predicted Crop', fontsize=12, fontweight='bold')
plt.ylabel('Actual Crop', fontsize=12, fontweight='bold')
plt.title('Confusion Matrix - SVM Model', fontsize=14, fontweight='bold')
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig('svm_confusion_matrix.png', dpi=300)
plt.show()

print("\nConfusion matrix saved as 'svm_confusion_matrix.png'")
