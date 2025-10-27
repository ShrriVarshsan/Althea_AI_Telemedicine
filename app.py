from flask import Flask, render_template, request
import pandas as pd
import pickle
import os

app = Flask(__name__)

# Load model safely
model_path = os.path.join(os.path.dirname(__file__), "model", "disease_model.pkl")
with open(model_path, "rb") as f:
    clf = pickle.load(f)

# Symptoms list
symptoms = [
    'Fever', 'Cough', 'Fatigue', 'Headache', 'RunnyNose', 'SoreThroat',
    'ChestPain', 'ShortnessOfBreath', 'MusclePain', 'LossOfSmell', 'Nausea'
]

@app.route("/", methods=["GET", "POST"])
def index():
    disease = None
    if request.method == "POST":
        input_vector = [1 if request.form.get(symptom) == "on" else 0 for symptom in symptoms]
        disease = clf.predict([input_vector])[0]
    return render_template("index.html", symptoms=symptoms, disease=disease)

if __name__ == "__main__":
    app.run(debug=True)
