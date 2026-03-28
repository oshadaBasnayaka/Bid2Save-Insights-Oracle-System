from flask import Flask, render_template, request
import pickle
import pandas as pd
import numpy as np
import os

app = Flask(__name__)

# Global storage for model assets
final_model = None
model_features = []

def load_competition_model():
    global final_model, model_features
    # Ensure this filename matches your exported pickle file exactly
    path = 'bid2save_final_model.pkl'
    if os.path.exists(path):
        try:
            with open(path, 'rb') as f:
                data = pickle.load(f)
            final_model = data['model']
            model_features = data['features']
            print(f"DEBUG: Competition Model Loaded. Expected Features: {len(model_features)}")
        except Exception as e:
            print(f"DEBUG: Load Failed: {e}")
    else:
        print(f"DEBUG: {path} not found in directory.")

# Load the model assets at server startup
load_competition_model()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if final_model is None:
            return render_template('index.html', prediction_text="Model Error: Server uninitialized.")

        # 1. Capture Raw Inputs from the UI
        price = float(request.form.get('Price', 0))
        lots = float(request.form.get('Lots', 0))
        is_joint = float(request.form.get('Joint', 0))

        # 2. COMPETITION LOGIC: Re-create Engineered Features
        # These must be recalculated live to match your winning training script
        price_per_lot = price / (lots + 1)
        high_value_joint = 1 if (price > 100000 and is_joint == 1) else 0

        # Build a dictionary of all features provided or calculated
        processed_inputs = {
            'tender_estimatedPrice_EUR': price,
            'tender_lots_count': lots,
            'tender_guarantee_required': float(request.form.get('Guarantee', 0)),
            'tender_has_variants': float(request.form.get('Variants', 0)),
            'tender_is_joint_procurement': is_joint,
            'tender_is_framework_agreement': float(request.form.get('Framework', 0)),
            'price_per_lot': price_per_lot,
            'high_value_joint': high_value_joint
        }

        # Debug print to verify data transfer in terminal
        print(f"DEBUG: Competition Inputs -> {processed_inputs}")

        # 3. Structural Alignment (The 2089-feature Template)
        # Initialize an empty row with 2089 zeros
        input_df = pd.DataFrame(0.0, index=[0], columns=model_features)

        # 4. Data Injection
        # Map our active inputs to their specific column indices in the 2089 template
        for key, value in processed_inputs.items():
            if key in input_df.columns:
                input_df.at[0, key] = value
        
        # Ensure column headers are strictly strings for XGBoost
        input_df.columns = [str(c) for c in input_df.columns]

        # 5. Execute Prediction
        prediction = final_model.predict(input_df)[0]
        probs = final_model.predict_proba(input_df)[0]
        
        # Rounding for UI presentation
        confidence = round(np.max(probs) * 100, 2)
        label = "Saving Expected" if prediction == 1 else "No Significant Saving"

        return render_template('index.html', 
                               prediction_text=f'Result: {label}',
                               confidence_text=f'{confidence}% System Confidence',
                               confidence_val=confidence,
                               ai_assistant_insight="Inference completed on competition-grade features.")

    except Exception as e:
        print(f"DEBUG Error: {e}")
        return render_template('index.html', prediction_text=f"Runtime Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)