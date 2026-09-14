import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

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

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Comparing Random Forest vs SVM")
print("="*80)

# Define models
models = {
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'SVM (RBF Kernel)': SVC(kernel='rbf', C=10, gamma='scale', random_state=42, probability=True)
}

# Store results
results = []

# Train and evaluate each model
for name, model in models.items():
    print(f"\nTraining {name}...")
    
    # Train
    model.fit(X_train_scaled, y_train)
    
    # Predict
    y_pred = model.predict(X_test_scaled)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    # Cross-validation
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
    cv_mean = cv_scores.mean()
    cv_std = cv_scores.std()
    
    results.append({
        'Model': name,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'CV Mean': cv_mean,
        'CV Std': cv_std
    })
    
    print(f"Accuracy: {accuracy*100:.2f}%")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print(f"Cross-Validation Mean: {cv_mean:.4f} (+/- {cv_std:.4f})")

print("\n" + "="*80)

# Create results DataFrame
results_df = pd.DataFrame(results)
print("\n### COMPARISON RESULTS ###\n")
print(results_df.to_string(index=False))

# Save results
results_df.to_csv('rf_vs_svm_comparison.csv', index=False)
print("\n\nResults saved to 'rf_vs_svm_comparison.csv'")

# Visualization 1: Accuracy Comparison
plt.figure(figsize=(10, 6))
bars = plt.bar(results_df['Model'], results_df['Accuracy'], 
               color=['#2E86AB', '#A23B72'], edgecolor='black', linewidth=1.5)
plt.xlabel('Model', fontsize=13, fontweight='bold')
plt.ylabel('Accuracy', fontsize=13, fontweight='bold')
plt.title('Random Forest vs SVM - Accuracy Comparison', fontsize=15, fontweight='bold')
plt.ylim([0.85, 1.0])

# Add value labels on bars
for i, (bar, val) in enumerate(zip(bars, results_df['Accuracy'])):
    plt.text(bar.get_x() + bar.get_width()/2, val + 0.005, 
             f'{val*100:.2f}%', ha='center', va='bottom', 
             fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('rf_vs_svm_accuracy.png', dpi=300)
plt.show()

# Visualization 2: Multi-metric Comparison
fig, ax = plt.subplots(figsize=(12, 7))
x = np.arange(len(results_df['Model']))
width = 0.2

metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

for i, metric in enumerate(metrics):
    bars = ax.bar(x + i*width, results_df[metric], width, label=metric, color=colors[i])
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=9)

ax.set_xlabel('Models', fontsize=12, fontweight='bold')
ax.set_ylabel('Score', fontsize=12, fontweight='bold')
ax.set_title('Random Forest vs SVM - Multi-Metric Comparison', fontsize=14, fontweight='bold')
ax.set_xticks(x + width * 1.5)
ax.set_xticklabels(results_df['Model'])
ax.legend(loc='lower right', fontsize=10)
ax.set_ylim([0.85, 1.0])
plt.tight_layout()
plt.savefig('rf_vs_svm_metrics.png', dpi=300)
plt.show()

print("\nVisualizations saved:")
print("1. rf_vs_svm_accuracy.png")
print("2. rf_vs_svm_metrics.png")

# Determine best model
best_model_idx = results_df['Accuracy'].idxmax()
best_model_name = results_df.loc[best_model_idx, 'Model']
best_accuracy = results_df.loc[best_model_idx, 'Accuracy']

print(f"\n🏆 Best Model: {best_model_name} with accuracy of {best_accuracy*100:.2f}%")
