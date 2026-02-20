import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
import joblib

# 1. Load the Dataset (Pima Indians Diabetes Dataset)
print("Loading dataset...")
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
column_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
data = pd.read_csv(url, names=column_names)

# 2. Preprocessing
# Replace zeros with NaN (Using lowercase np.nan for compatibility)
zero_not_accepted = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for column in zero_not_accepted:
    data[column] = data[column].replace(0, np.nan)
    mean = data[column].mean(skipna=True)
    data[column] = data[column].fillna(mean)

# Split features and target
X = data.drop('Outcome', axis=1)
y = data['Outcome']

# Split into Training and Testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale the data (CRITICAL for hybrid models)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Train "Multi-Source" Models

# Source 1: Random Forest (The Structural Expert)
print("Training Random Forest...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train_scaled, y_train)
rf_acc = accuracy_score(y_test, rf_model.predict(X_test_scaled))
print(f" >> Random Forest Accuracy: {rf_acc * 100:.2f}%")

# Source 2: XGBoost (The Pattern Expert)
print("Training XGBoost...")
xgb_model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
xgb_model.fit(X_train_scaled, y_train)
xgb_acc = accuracy_score(y_test, xgb_model.predict(X_test_scaled))
print(f" >> XGBoost Accuracy: {xgb_acc * 100:.2f}%")

# 4. Save the "Brain"
print("Saving models and scaler...")
joblib.dump(rf_model, 'rf_model.pkl')
joblib.dump(xgb_model, 'xgb_model.pkl')
joblib.dump(scaler, 'scaler.pkl')

print("✅ Success! Model files (rf_model.pkl, xgb_model.pkl, scaler.pkl) created.")