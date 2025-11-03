from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load the trained model
model = pickle.load(open('heart_model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/prediction', methods=['GET', 'POST'])
def prediction():
    if request.method == 'POST':
        # Get form data
        age = int(request.form['age'])
        sex = int(request.form['sex'])
        chestpain = int(request.form['chest_pain_type'])
        bp = int(request.form['bp'])
        chol = int(request.form['cholesterol'])
        st_depression = float(request.form['st_depression'])
        slope = int(request.form['slope'])
        vessels = int(request.form['num_vessels'])
        thallium = int(request.form['thallium'])

        # Convert to numpy array for model
        input_features = np.array([[age, sex, chestpain, bp, chol,
                                    st_depression, slope, vessels, thallium]])
        
        # Predict
        prediction = model.predict(input_features)[0]

        # Determine risk text
        if prediction == 0:
            risk_text = "Low Risk"
        else:
            risk_text = "High Risk"

        return render_template('result.html', prediction_text=risk_text)
    else:
        return render_template('prediction.html')

if __name__ == '__main__':
    app.run(debug=True)
