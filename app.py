from flask import Flask, render_template, request
import joblib
import numpy as np

# Initialize Flask app
app = Flask(__name__)

# Load saved model and preprocessing objects
accuracy = joblib.load("accuracy.pkl")
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

le_sex = joblib.load("le_sex.pkl")
le_bp = joblib.load("le_bp.pkl")
le_cholesterol = joblib.load("le_cholesterol.pkl")
le_drug = joblib.load("le_drug.pkl")


# Home Route
@app.route('/')
def home():
    return render_template("index_drug.html",
                           accuracy=round(accuracy*100, 2))


# Prediction Route
@app.route('/predict', methods=['POST'])
def predict():

    try:
        # Get input values from form
        age = float(request.form['age'])
        sex = request.form['sex']
        bp = request.form['bp']
        cholesterol = request.form['cholesterol']
        na_to_k = float(request.form['na_to_k'])

        # Encode categorical features
        sex_encoded = le_sex.transform([sex])[0]
        bp_encoded = le_bp.transform([bp])[0]
        cholesterol_encoded = le_cholesterol.transform([cholesterol])[0]

        # Create input array
        import pandas as pd

        input_df = pd.DataFrame([{
            'Age': age,
            'Sex': sex_encoded,
            'BP': bp_encoded,
            'Cholesterol': cholesterol_encoded,
            'Na_to_K': na_to_k
        }])

        # Scale input
        input_scaled = scaler.transform(input_df)

        # Predict
        prediction = model.predict(input_scaled)

        # Convert prediction back to original label
        final_output = le_drug.inverse_transform(prediction)[0]

        return render_template("index_drug.html",
                       prediction=final_output,
                       accuracy=round(accuracy*100, 2))

    except Exception as e:
        return render_template("index_drug.html", prediction="Error: " + str(e))


# Run app
if __name__ == '__main__':
    app.run(debug=True)