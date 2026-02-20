import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc, classification_report
import os

# Create a folder to save the images
if not os.path.exists('project_plots'):
    os.makedirs('project_plots')

print("Loading Data...")
# 1. Load & Preprocess (Same as train_model.py)
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
column_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
data = pd.read_csv(url, names=column_names)

zero_not_accepted = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for column in zero_not_accepted:
    data[column] = data[column].replace(0, np.nan)
    mean = data[column].mean(skipna=True)
    data[column] = data[column].fillna(mean)

X = data.drop('Outcome', axis=1)
y = data['Outcome']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train the Hybrid Components
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train_scaled, y_train)

xgb_model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
xgb_model.fit(X_train_scaled, y_train)

print("Generating Plots...")

# --- PLOT 1: CONFUSION MATRIX (For Random Forest) ---
# Shows True Positives, False Positives, etc.
fig, ax = plt.subplots(figsize=(6, 5))
y_pred_rf = rf_model.predict(X_test_scaled)
cm = confusion_matrix(y_test, y_pred_rf)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['No Diabetes', 'Diabetes'], yticklabels=['No Diabetes', 'Diabetes'])
plt.title('Confusion Matrix (Random Forest)')
plt.ylabel('Actual Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('project_plots/1_confusion_matrix.png')
plt.close()
print(" >> Saved Confusion Matrix")

# --- PLOT 2: ROC CURVE & AUC (Comparison) ---
# Shows how good the model is at distinguishing classes
rf_probs = rf_model.predict_proba(X_test_scaled)[:, 1]
xgb_probs = xgb_model.predict_proba(X_test_scaled)[:, 1]

rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_probs)
xgb_fpr, xgb_tpr, _ = roc_curve(y_test, xgb_probs)

plt.figure(figsize=(8, 6))
plt.plot(rf_fpr, rf_tpr, label=f'Random Forest (AUC = {auc(rf_fpr, rf_tpr):.2f})')
plt.plot(xgb_fpr, xgb_tpr, label=f'XGBoost (AUC = {auc(xgb_fpr, xgb_tpr):.2f})', linestyle='--')
plt.plot([0, 1], [0, 1], 'k--', alpha=0.5) # Random guess line
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve: Model Comparison')
plt.legend(loc='lower right')
plt.grid(alpha=0.3)
plt.savefig('project_plots/2_roc_curve.png')
plt.close()
print(" >> Saved ROC Curve")

# --- PLOT 3: FEATURE IMPORTANCE (The "Explainability" Plot) ---
# Shows which factors matter most (Using XGBoost logic)
plt.figure(figsize=(10, 6))
importances = xgb_model.feature_importances_
indices = np.argsort(importances)[::-1]
plt.title('Feature Importance (Ranked by Impact)')
plt.bar(range(X.shape[1]), importances[indices], align='center', color='#764ba2')
plt.xticks(range(X.shape[1]), [X.columns[i] for i in indices], rotation=45)
plt.tight_layout()
plt.savefig('project_plots/3_feature_importance.png')
plt.close()
print(" >> Saved Feature Importance Graph")

# --- PLOT 4: CLASS DISTRIBUTION ---
# Justifies why we check accuracy (shows if data is imbalanced)
plt.figure(figsize=(6, 5))
sns.countplot(x='Outcome', data=data, palette='viridis')
plt.title('Class Distribution (0: Healthy, 1: Diabetic)')
plt.xlabel('Outcome')
plt.ylabel('Count')
plt.savefig('project_plots/4_class_distribution.png')
plt.close()
print(" >> Saved Class Distribution")

# --- PLOT 5: LEARNING CURVE ---
# Shows if the model needs more data (Academic Standard)
train_sizes, train_scores, test_scores = learning_curve(
    RandomForestClassifier(random_state=42), X_train_scaled, y_train, cv=5, n_jobs=-1, 
    train_sizes=np.linspace(0.1, 1.0, 5))

train_mean = np.mean(train_scores, axis=1)
test_mean = np.mean(test_scores, axis=1)

plt.figure(figsize=(8, 6))
plt.plot(train_sizes, train_mean, 'o-', color="r", label="Training score")
plt.plot(train_sizes, test_mean, 'o-', color="g", label="Cross-validation score")
plt.title("Learning Curve (Random Forest)")
plt.xlabel("Training examples")
plt.ylabel("Score")
plt.legend(loc="best")
plt.grid(alpha=0.3)
plt.savefig('project_plots/5_learning_curve.png')
plt.close()
print(" >> Saved Learning Curve")

print("\n✅ All plots saved in 'project_plots' folder!")