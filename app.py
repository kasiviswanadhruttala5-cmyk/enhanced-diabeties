from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import joblib

app = Flask(__name__)

# 1. Load the "Brain" (Models & Scaler)
# Ensure these files are in the same folder or update paths
try:
    rf_model = joblib.load('rf_model.pkl')
    xgb_model = joblib.load('xgb_model.pkl')
    scaler = joblib.load('scaler.pkl')
except:
    print("Error: Model files not found. Please run train_model.py first.")

# 2. Logic: Lifestyle Suggestions & Medical Advice
def generate_advice(risk_prob, inputs):
    # inputs is a dict of user values: {'Glucose': 120, 'BMI': 25...}
    
    advice = {
        'risk_category': 'Low',
        'suggestions': [],
        'factors': [],
        'doctor_msg': 'Routine checkup recommended annually.'
    }

    # Determine Category
    if risk_prob < 0.30:
        advice['risk_category'] = 'Low Risk'
        advice['suggestions'].append("Maintain your current healthy lifestyle.")
    elif risk_prob < 0.70:
        advice['risk_category'] = 'Medium Risk'
        advice['doctor_msg'] = 'Consult a General Physician for a preventive checkup.'
    else:
        advice['risk_category'] = 'High Risk'
        advice['doctor_msg'] = 'Immediate consultation with an Endocrinologist is strictly recommended.'

    # Factor Analysis (Rule-Based Logic for Explanation)
    # We check standard medical thresholds to tell the user *WHY*
    if inputs['Glucose'] > 140:
        advice['factors'].append("High Glucose Levels")
        advice['suggestions'].append("Reduce sugar intake and complex carbs. Try Intermittent Fasting.")
    
    if inputs['BMI'] > 25:
        advice['factors'].append("Elevated BMI (Overweight)")
        advice['suggestions'].append("Incorporate 30 mins of cardio daily (Walking/Swimming).")
        
    if inputs['BloodPressure'] > 80: # Diastolic check roughly
        advice['factors'].append("High Blood Pressure")
        advice['suggestions'].append("Reduce sodium (salt) intake and manage stress.")

    if not advice['factors']:
        advice['factors'].append("General Genetic/Age Factors")

    return advice

# 3. Routes
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        # Get data from form
        features = [
            float(request.form['pregnancies']),
            float(request.form['glucose']),
            float(request.form['bloodpressure']),
            float(request.form['skinthickness']),
            float(request.form['insulin']),
            float(request.form['bmi']),
            float(request.form['dpf']),
            float(request.form['age'])
        ]
        
        # Prepare for model
        final_features = np.array([features])
        final_features_scaled = scaler.transform(final_features)

        # Multi-Source Prediction (Hybrid)
        p1 = rf_model.predict_proba(final_features_scaled)[0][1]  # RF Probability
        p2 = xgb_model.predict_proba(final_features_scaled)[0][1] # XGB Probability
        
        # The Hybrid Logic: Weighted Average
        # We trust XGBoost slightly more (0.6 weight) usually, but simple avg (0.5) is fine too
        hybrid_risk = (p1 + p2) / 2 
        risk_percentage = round(hybrid_risk * 100, 2)

        # Generate Report Data
        input_dict = {
            'Glucose': features[1],
            'BloodPressure': features[2],
            'BMI': features[5]
        }
        report = generate_advice(hybrid_risk, input_dict)

        return render_template('result.html', 
                               risk_score=risk_percentage,
                               category=report['risk_category'],
                               factors=report['factors'],
                               suggestions=report['suggestions'],
                               doctor_msg=report['doctor_msg'])

if __name__ == '__main__':
    app.run(debug=True)