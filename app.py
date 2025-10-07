from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)


model = joblib.load('model.pkl')

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/predict')
def predict():
    return render_template('predict.html')

@app.route('/result', methods=['POST'])
def result():
    
    age = float(request.form['Age'])
    weight = float(request.form['Weight'])
    height = float(request.form['Height'])
    neck = float(request.form['Neck'])
    chest = float(request.form['Chest'])
    abdomen = float(request.form['Abdomen'])
    hip = float(request.form['Hip'])
    thigh = float(request.form['Thigh'])

   
    input_features = np.array([[age, weight, height, neck, chest, abdomen, hip, thigh]])
    body_fat_kg = model.predict(input_features)[0]
    body_fat_percent = (body_fat_kg / weight) * 100

   
    body_fat_kg = round(body_fat_kg, 2)
    body_fat_percent = round(body_fat_percent, 2)

    return render_template('result.html', body_fat_kg=body_fat_kg, prediction=body_fat_percent)

if __name__ == '__main__':
    app.run(debug=True)
