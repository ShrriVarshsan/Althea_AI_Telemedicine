from flask import Flask, render_template, request, redirect, url_for, session
import pickle
import os

app = Flask(__name__)
app.secret_key = "althea_secret_key"

# Load trained model
with open("model/disease_model.pkl", "rb") as f:
    clf = pickle.load(f)

# Symptoms list
symptoms = ['Fever','Cough','Fatigue','Headache','RunnyNose','SoreThroat',
            'ChestPain','ShortnessOfBreath','MusclePain','LossOfSmell','Nausea']

# Dictionary: doctor_name → list of patient records
doctor_patients = {}

# -------------------------------
# ROUTE 1: Home Page
# -------------------------------
@app.route("/")
def home():
    return render_template("home.html")

# -------------------------------
# ROUTE 2: Patient Login
# -------------------------------
@app.route("/patient_login", methods=["GET", "POST"])
def patient_login():
    if request.method == "POST":
        patient_name = request.form["patient_name"]
        doctor_name = request.form["doctor_name"]

        session["patient_name"] = patient_name
        session["doctor_name"] = doctor_name

        return redirect(url_for("predict"))
    return render_template("patient_login.html")

# -------------------------------
# ROUTE 3: Disease Prediction
# -------------------------------
@app.route("/predict", methods=["GET", "POST"])
def predict():
    if "patient_name" not in session:
        return redirect(url_for("patient_login"))

    disease = None
    if request.method == "POST":
        input_vector = [1 if request.form.get(symptom) == "on" else 0 for symptom in symptoms]
        disease = clf.predict([input_vector])[0]
        session["disease"] = disease

        doctor = session["doctor_name"]

        # Add new patient record under doctor
        if doctor not in doctor_patients:
            doctor_patients[doctor] = []
        doctor_patients[doctor].append({
            "patient": session["patient_name"],
            "disease": disease
        })

        return render_template("index.html", symptoms=symptoms, disease=disease, patient=session["patient_name"])

    return render_template("index.html", symptoms=symptoms, patient=session["patient_name"])

# -------------------------------
# ROUTE 4: Doctor Login
# -------------------------------
@app.route("/doctor_login", methods=["GET", "POST"])
def doctor_login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        # Universal doctor login (for demo)
        if password == "althea123":
            session["doctor_logged_in"] = True
            session["doctor_username"] = username
            return redirect(url_for("doctor_dashboard"))

    return render_template("doctor_login.html")

# -------------------------------
# ROUTE 5: Doctor Dashboard
# -------------------------------
@app.route("/doctor_dashboard")
def doctor_dashboard():
    if not session.get("doctor_logged_in"):
        return redirect(url_for("doctor_login"))

    doctor = session.get("doctor_username")
    patients = doctor_patients.get(doctor, [])

    return render_template("doctor_dashboard.html", doctor=doctor, patients=patients)

# -------------------------------
# ROUTE 6: Logout
# -------------------------------
@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("home"))

if __name__ == "__main__":
    app.run(debug=True)
