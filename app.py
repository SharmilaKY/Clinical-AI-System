from flask import Flask, render_template, request, redirect, url_for, send_file, jsonify, session
import sqlite3
import joblib
import os
from collections import Counter
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from flask_mail import Mail, Message

app = Flask(__name__)
app.secret_key = "clinical_ai_secret_key"

app.config["MAIL_SERVER"] = "smtp.gmail.com"
app.config["MAIL_PORT"] = 587
app.config["MAIL_USE_TLS"] = True
app.config["MAIL_USERNAME"] = "your_email@gmail.com"
app.config["MAIL_PASSWORD"] = "your_gmail_app_password"

mail = Mail(app)


def init_db():
    conn = sqlite3.connect("database.db")

    conn.execute("""
    CREATE TABLE IF NOT EXISTS patients(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        age INTEGER,
        gender TEXT,
        height REAL,
        weight REAL,
        symptoms TEXT,
        disease TEXT,
        confidence REAL,
        risk TEXT
    )
    """)

    conn.execute("""
    CREATE TABLE IF NOT EXISTS patient_timeline(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        patient_id INTEGER,
        event_type TEXT,
        event_text TEXT,
        risk TEXT,
        disease TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)

    conn.commit()
    conn.close()


init_db()


try:
    model = joblib.load("models/disease_model.pkl")
except:
    model = None
    print("Disease model not found")


medicine_db = {
    "Flu": {"medicine": "Paracetamol", "dosage": "500mg twice daily", "advice": "Drink warm fluids and rest"},
    "Covid": {"medicine": "Doctor Consultation", "dosage": "As prescribed", "advice": "Isolation and monitoring"},
    "Migraine": {"medicine": "Ibuprofen", "dosage": "400mg when required", "advice": "Avoid bright lights"},
    "Typhoid": {"medicine": "Antibiotics", "dosage": "Doctor prescribed", "advice": "Hydration and healthy diet"},
    "Cold": {"medicine": "Cetirizine", "dosage": "10mg daily", "advice": "Steam inhalation"},
    "Bronchitis": {"medicine": "Cough Syrup", "dosage": "10ml twice daily", "advice": "Avoid smoking"},
    "Stress": {"medicine": "Relaxation Therapy", "dosage": "Daily", "advice": "Meditation and proper sleep"},
    "Dengue": {"medicine": "Fluid Therapy", "dosage": "As advised", "advice": "Immediate medical attention"},
    "Sinusitis": {"medicine": "Nasal Spray", "dosage": "Twice daily", "advice": "Steam inhalation"},
    "Viral Fever": {"medicine": "Paracetamol", "dosage": "500mg every 6 hours", "advice": "Take sufficient rest"}
}

diet_db = {
    "Flu": ["Warm Soup", "Orange Juice", "Boiled Vegetables"],
    "Covid": ["Protein Rich Foods", "Vitamin C Fruits", "Plenty of Water"],
    "Dengue": ["Papaya Leaf Juice", "Coconut Water", "Pomegranate"],
    "Cold": ["Hot Tea", "Honey", "Soup"],
    "Migraine": ["Magnesium Rich Foods", "Nuts", "Spinach"]
}

exercise_db = {
    "Low": ["Walking 20 mins", "Stretching"],
    "Medium": ["Walking 15 mins", "Breathing Exercises"],
    "Emergency": ["Avoid exercise", "Doctor supervision required"]
}

disease_info = {
    "Flu": "Influenza is a viral infection.",
    "Covid": "COVID-19 affects the respiratory system.",
    "Dengue": "Dengue is spread by mosquitoes.",
    "Cold": "Common cold is caused by viruses.",
    "Migraine": "Migraine can cause headache, light sensitivity, and nausea.",
    "Typhoid": "Typhoid is a bacterial infection that needs medical care.",
    "Bronchitis": "Bronchitis affects the airways and may cause cough and chest discomfort.",
    "Viral Fever": "Viral fever is usually caused by viral infection."
}


def login_required():
    return session.get("doctor_logged_in")


def predict_disease(fever, cough, headache, fatigue):
    if model is None:
        return "Model Not Found", 0

    symptoms = [[fever, cough, headache, fatigue]]
    prediction = model.predict(symptoms)[0]
    confidence = max(model.predict_proba(symptoms)[0]) * 100

    return prediction, round(confidence, 2)


def explainable_ai_agent(fever, cough, headache, fatigue, disease, confidence):
    feature_explanations = []

    if fever:
        feature_explanations.append({
            "feature": "Fever",
            "impact": "High",
            "reason": "Fever strongly supports infectious or inflammatory conditions."
        })

    if cough:
        feature_explanations.append({
            "feature": "Cough",
            "impact": "Medium",
            "reason": "Cough supports respiratory illnesses such as cold, flu, covid, or bronchitis."
        })

    if headache:
        feature_explanations.append({
            "feature": "Headache",
            "impact": "Medium",
            "reason": "Headache can appear in viral fever, dengue, migraine, sinusitis, or stress."
        })

    if fatigue:
        feature_explanations.append({
            "feature": "Fatigue",
            "impact": "Medium",
            "reason": "Fatigue is common in infections and systemic illness."
        })

    if not feature_explanations:
        feature_explanations.append({
            "feature": "No major symptoms selected",
            "impact": "Low",
            "reason": "The model has limited evidence for a confident diagnosis."
        })

    uncertainty_low = max(round(confidence - 8, 2), 0)
    uncertainty_high = min(round(confidence + 8, 2), 100)

    sensitivity = []

    if fever:
        sensitivity.append("Removing fever may reduce likelihood of infectious diseases.")
    if cough:
        sensitivity.append("Removing cough may reduce likelihood of respiratory conditions.")
    if headache:
        sensitivity.append("Severe headache may increase concern for dengue, migraine, or sinusitis.")
    if fatigue:
        sensitivity.append("Worsening fatigue may increase clinical risk.")

    if not sensitivity:
        sensitivity.append("Adding more symptom details would improve prediction reliability.")

    return {
        "summary": f"The model predicted {disease} based on the selected symptom pattern.",
        "uncertainty_range": f"{uncertainty_low}% - {uncertainty_high}%",
        "feature_explanations": feature_explanations,
        "sensitivity": sensitivity
    }


def symptom_intake_agent(symptom_text, fever, cough, headache, fatigue):
    symptoms = []

    if fever:
        symptoms.append("Fever")
    if cough:
        symptoms.append("Cough")
    if headache:
        symptoms.append("Headache")
    if fatigue:
        symptoms.append("Fatigue")

    if not symptoms:
        symptoms.append("No major symptoms selected")

    return {
        "summary": "Structured symptoms identified: " + ", ".join(symptoms),
        "symptoms": symptoms
    }


def diagnostic_reasoning_agent(fever, cough, headache, fatigue):
    possible_conditions = []

    if fever and cough and fatigue:
        possible_conditions.extend(["Flu", "Covid", "Viral Fever", "Bronchitis"])

    if fever and headache and fatigue:
        possible_conditions.extend(["Dengue", "Viral Fever", "Typhoid"])

    if cough and not fever:
        possible_conditions.extend(["Cold", "Allergy", "Bronchitis"])

    if headache and not cough:
        possible_conditions.extend(["Migraine", "Stress", "Sinusitis"])

    if not possible_conditions:
        possible_conditions.append("General Health Check Recommended")

    possible_conditions = list(dict.fromkeys(possible_conditions))

    return {
        "possible_conditions": possible_conditions,
        "summary": "Possible conditions considered: " + ", ".join(possible_conditions)
    }


def risk_stratification_agent(age, bmi, fever, cough, headache, fatigue):
    risk_score = 0
    flags = []

    if age > 60:
        risk_score += 3
        flags.append("Older age risk")

    if fever:
        risk_score += 2
    if cough:
        risk_score += 1
    if headache:
        risk_score += 1
    if fatigue:
        risk_score += 1

    if bmi > 30:
        risk_score += 2
        flags.append("High BMI risk")

    if fever and headache and fatigue:
        risk_score += 1
        flags.append("Combined fever, headache, and fatigue")

    if risk_score >= 7:
        urgency = "Emergency"
        summary = "Urgent medical evaluation is recommended."
    elif risk_score >= 4:
        urgency = "Medium"
        summary = "Medical consultation is recommended if symptoms continue or worsen."
    else:
        urgency = "Low"
        summary = "Monitor symptoms and follow basic care guidance."

    return {
        "risk_score": risk_score,
        "urgency": urgency,
        "flags": flags,
        "summary": summary
    }


def drug_safety_agent(medicine_info, allergies, current_medicines):
    warnings = []
    medicine = medicine_info.get("medicine", "").lower()
    allergies_text = allergies.lower()
    current_text = current_medicines.lower()

    if allergies_text and medicine in allergies_text:
        warnings.append("Possible allergy conflict with recommended medicine.")

    if "ibuprofen" in medicine:
        warnings.append("Use ibuprofen only with medical advice, especially with dengue-like illness or bleeding risk.")

    if "antibiotics" in medicine:
        warnings.append("Antibiotics should be taken only when prescribed by a doctor.")

    if "paracetamol" in medicine:
        warnings.append("Avoid exceeding the recommended daily dose of paracetamol.")

    if current_text:
        warnings.append("Current medicines should be reviewed by a doctor before adding new medication.")

    if not warnings:
        warnings.append("No obvious medicine safety warning detected from provided information.")

    return {
        "warnings": warnings,
        "summary": "Drug safety screening completed."
    }


def evidence_checker_agent(risk):
    notes = [
        "This result is AI-assisted and must be confirmed by a qualified medical professional.",
        "Emergency symptoms such as breathing difficulty, chest pain, confusion, fainting, severe dehydration, or rapidly worsening illness require urgent care.",
        "Medicine recommendations are general and should be verified with patient history and clinical guidelines."
    ]

    if risk == "Emergency":
        notes.append("Emergency-risk cases should not rely on AI output alone.")

    return {
        "notes": notes,
        "summary": "Clinical safety review completed."
    }


def multi_agent_clinical_workflow(symptom_text, medicine_info, age, bmi, fever, cough, headache, fatigue, allergies, current_medicines):
    intake = symptom_intake_agent(symptom_text, fever, cough, headache, fatigue)
    diagnosis = diagnostic_reasoning_agent(fever, cough, headache, fatigue)
    risk_review = risk_stratification_agent(age, bmi, fever, cough, headache, fatigue)
    drug_safety = drug_safety_agent(medicine_info, allergies, current_medicines)
    evidence = evidence_checker_agent(risk_review["urgency"])

    return {
        "intake": intake,
        "diagnosis": diagnosis,
        "risk_review": risk_review,
        "drug_safety": drug_safety,
        "evidence": evidence
    }


def get_patient(patient_id):
    conn = sqlite3.connect("database.db")
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM patients WHERE id = ?", (patient_id,))
    patient = cursor.fetchone()
    conn.close()
    return patient


def get_patient_timeline(patient_id):
    conn = sqlite3.connect("database.db")
    cursor = conn.cursor()

    cursor.execute("""
    SELECT event_type, event_text, risk, disease, created_at
    FROM patient_timeline
    WHERE patient_id = ?
    ORDER BY created_at ASC
    """, (patient_id,))

    timeline = cursor.fetchall()
    conn.close()

    return timeline


def generate_pdf(patient_id):
    conn = sqlite3.connect("database.db")
    cursor = conn.cursor()

    cursor.execute("""
    SELECT *
    FROM patients
    WHERE id=?
    """, (patient_id,))

    patient = cursor.fetchone()

    conn.close()

    if not patient:
        return None

    os.makedirs("reports", exist_ok=True)

    pdf_path = f"reports/patient_{patient_id}.pdf"

    c = canvas.Canvas(pdf_path, pagesize=A4)

    width, height = A4

    # ===============================
    # HOSPITAL HEADER
    # ===============================

    c.setFont("Helvetica-Bold", 18)
    c.drawString(160, 800, "AI MULTI-SPECIALITY HOSPITAL")

    c.setFont("Helvetica", 10)
    c.drawString(220, 785, "Clinical Decision Support Report")

    c.line(40, 775, 550, 775)

    # ===============================
    # PATIENT DETAILS
    # ===============================

    c.setFont("Helvetica-Bold", 14)
    c.drawString(40, 740, "PATIENT DETAILS")

    c.setFont("Helvetica", 11)

    c.drawString(50, 715, f"Patient ID : {patient[0]}")
    c.drawString(50, 695, f"Name : {patient[1]}")
    c.drawString(50, 675, f"Age : {patient[2]}")
    c.drawString(50, 655, f"Gender : {patient[3]}")
    c.drawString(50, 635, f"Height : {patient[4]} cm")
    c.drawString(50, 615, f"Weight : {patient[5]} kg")

    # ===============================
    # CLINICAL ANALYSIS
    # ===============================

    c.setFont("Helvetica-Bold", 14)
    c.drawString(40, 580, "AI CLINICAL ANALYSIS")

    c.setFont("Helvetica", 11)

    c.drawString(50, 555, f"Symptoms : {patient[6]}")
    c.drawString(50, 535, f"Predicted Disease : {patient[7]}")
    c.drawString(50, 515, f"Confidence : {patient[8]}%")
    c.drawString(50, 495, f"Risk Level : {patient[9]}")

    # ===============================
    # TRIAGE
    # ===============================

    if patient[9] == "High":
        priority = "EMERGENCY"
    elif patient[9] == "Medium":
        priority = "URGENT OPD"
    else:
        priority = "NORMAL CONSULTATION"

    c.setFont("Helvetica-Bold", 14)
    c.drawString(40, 455, "TRIAGE ASSESSMENT")

    c.setFont("Helvetica", 11)

    c.drawString(50, 430, f"Priority : {priority}")

    # ===============================
    # MEDICINE
    # ===============================

    medicine_info = medicine_db.get(
        patient[7],
        {
            "medicine": "Consult Doctor",
            "dosage": "N/A",
            "advice": "Professional Consultation Required"
        }
    )

    c.setFont("Helvetica-Bold", 14)
    c.drawString(40, 390, "MEDICATION PLAN")

    c.setFont("Helvetica", 11)

    c.drawString(50, 365, f"Medicine : {medicine_info['medicine']}")
    c.drawString(50, 345, f"Dosage : {medicine_info['dosage']}")

    # ===============================
    # ADVICE
    # ===============================

    c.setFont("Helvetica-Bold", 14)
    c.drawString(40, 305, "CLINICAL ADVICE")

    c.setFont("Helvetica", 11)

    c.drawString(50, 280, medicine_info["advice"])

    # ===============================
    # AI SUMMARY
    # ===============================

    c.setFont("Helvetica-Bold", 14)
    c.drawString(40, 240, "AI SUMMARY")

    c.setFont("Helvetica", 10)

    summary = (
        f"The AI system predicts "
        f"{patient[7]} with "
        f"{patient[8]}% confidence. "
        f"Risk level is {patient[9]}."
    )

    c.drawString(50, 215, summary)

    # ===============================
    # FOOTER
    # ===============================

    c.line(40, 120, 550, 120)

    c.setFont("Helvetica-Bold", 12)

    c.drawString(50, 95, "AI Clinical Assistant")
    c.drawString(50, 75, "Verified by Hospital AI System")

    c.save()

    return pdf_path


@app.route("/")
def home():
    if not login_required():
        return render_template("doctor_login.html")

    return render_template("index.html")


@app.route("/doctor_login", methods=["GET", "POST"])
def doctor_login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        if username == "doctor" and password == "1234":
            session["doctor_logged_in"] = True
            return redirect(url_for("home"))

        return "Invalid username or password"

    return render_template("doctor_login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("doctor_login"))


@app.route("/predict", methods=["POST"])
def predict():
    if not login_required():
        return redirect(url_for("doctor_login"))

    name = request.form["name"]
    age = int(request.form["age"])
    gender = request.form["gender"]
    height = float(request.form["height"])
    weight = float(request.form["weight"])
    allergies = request.form.get("allergies", "")
    current_medicines = request.form.get("current_medicines", "")

    fever = 1 if request.form.get("fever") else 0
    cough = 1 if request.form.get("cough") else 0
    headache = 1 if request.form.get("headache") else 0
    fatigue = 1 if request.form.get("fatigue") else 0

    selected_symptoms = []

    if fever:
        selected_symptoms.append("Fever")
    if cough:
        selected_symptoms.append("Cough")
    if headache:
        selected_symptoms.append("Headache")
    if fatigue:
        selected_symptoms.append("Fatigue")

    symptom_text = ", ".join(selected_symptoms) if selected_symptoms else "No symptoms"

    disease, confidence = predict_disease(fever, cough, headache, fatigue)

    xai_report = explainable_ai_agent(
        fever,
        cough,
        headache,
        fatigue,
        disease,
        confidence
    )

    bmi = round(weight / ((height / 100) ** 2), 2)

    if bmi < 18.5:
        bmi_category = "Underweight"
    elif bmi < 25:
        bmi_category = "Normal"
    elif bmi < 30:
        bmi_category = "Overweight"
    else:
        bmi_category = "Obese"

    medicine_info = medicine_db.get(
        disease,
        {
            "medicine": "Consult Doctor",
            "dosage": "N/A",
            "advice": "Professional consultation required"
        }
    )

    agent_workflow = multi_agent_clinical_workflow(
        symptom_text,
        medicine_info,
        age,
        bmi,
        fever,
        cough,
        headache,
        fatigue,
        allergies,
        current_medicines
    )

    risk = agent_workflow["risk_review"]["urgency"]

    health_score = 100

    if bmi > 25:
        health_score -= 15
    if risk == "Medium":
        health_score -= 10
    if risk == "Emergency":
        health_score -= 25

    health_score = max(health_score, 0)

    diet_plan = diet_db.get(disease, ["Healthy Balanced Diet"])
    exercise_plan = exercise_db.get(risk, ["Walking"])
    disease_description = disease_info.get(disease, "Information unavailable")

    emergency_alert = (
        "Immediate Medical Attention Required"
        if risk == "Emergency"
        else "No Emergency Detected"
    )

    doctor_note = (
        "Immediate doctor consultation recommended."
        if risk == "Emergency"
        else "Continue monitoring symptoms."
    )

    summary = (
        f"The patient shows symptoms of {symptom_text}. "
        f"The AI predicts {disease} with {confidence}% confidence. "
        f"Risk level: {risk}. Recommended medicine: {medicine_info['medicine']}."
    )

    conn = sqlite3.connect("database.db")
    cursor = conn.cursor()

    cursor.execute("""
    INSERT INTO patients
    (name, age, gender, height, weight, symptoms, disease, confidence, risk)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        name,
        age,
        gender,
        height,
        weight,
        symptom_text,
        disease,
        confidence,
        risk
    ))

    patient_id = cursor.lastrowid

    cursor.execute("""
    INSERT INTO patient_timeline
    (patient_id, event_type, event_text, risk, disease)
    VALUES (?, ?, ?, ?, ?)
    """, (
        patient_id,
        "Diagnosis",
        f"Symptoms: {symptom_text}. Predicted disease: {disease}. Confidence: {confidence}%.",
        risk,
        disease
    ))

    conn.commit()
    conn.close()

    timeline = get_patient_timeline(patient_id)

    return render_template(
        "report.html",
        patient_id=patient_id,
        name=name,
        age=age,
        gender=gender,
        height=height,
        weight=weight,
        allergies=allergies,
        current_medicines=current_medicines,
        symptom_text=symptom_text,
        bmi=bmi,
        bmi_category=bmi_category,
        disease=disease,
        confidence=confidence,
        risk=risk,
        health_score=health_score,
        medicine_info=medicine_info,
        diet_plan=diet_plan,
        exercise_plan=exercise_plan,
        disease_description=disease_description,
        emergency_alert=emergency_alert,
        doctor_note=doctor_note,
        summary=summary,
        agent_workflow=agent_workflow,
        xai_report=xai_report,
        timeline=timeline
    )


@app.route("/dashboard")
def dashboard():
    if not login_required():
        return redirect(url_for("doctor_login"))

    conn = sqlite3.connect("database.db")
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM patients")
    patients = cursor.fetchall()
    conn.close()

    diseases = [patient[7] for patient in patients]
    risks = [patient[9] for patient in patients]

    disease_count = Counter(diseases)
    risk_count = Counter(risks)

    return render_template(
        "dashboard.html",
        patients=patients,
        disease_labels=list(disease_count.keys()),
        disease_values=list(disease_count.values()),
        risk_labels=list(risk_count.keys()),
        risk_values=list(risk_count.values())
    )


@app.route("/download_report/<int:patient_id>")
def download_report(patient_id):
    if not login_required():
        return redirect(url_for("doctor_login"))

    pdf_path = generate_pdf(patient_id)

    if not pdf_path:
        return "Patient not found"

    return send_file(pdf_path, as_attachment=True)


@app.route("/send_email/<int:patient_id>", methods=["POST"])
def send_email(patient_id):
    if not login_required():
        return redirect(url_for("doctor_login"))

    email = request.form["email"]
    patient = get_patient(patient_id)

    if not patient:
        return "Patient not found"

    pdf_path = generate_pdf(patient_id)

    msg = Message(
        subject="Clinical AI Patient Report",
        sender=app.config["MAIL_USERNAME"],
        recipients=[email]
    )

    msg.body = f"""
Hello,

Please find attached the Clinical AI report for {patient[1]}.

Predicted Disease: {patient[7]}
Confidence: {patient[8]}%
Risk Level: {patient[9]}

This is an AI-generated report. Please consult a doctor.
"""

    with app.open_resource(pdf_path) as file:
        msg.attach(
            f"patient_report_{patient_id}.pdf",
            "application/pdf",
            file.read()
        )

    mail.send(msg)

    return "Email sent successfully"


@app.route("/chatbot")
def chatbot():
    if not login_required():
        return redirect(url_for("doctor_login"))

    return render_template("chatbot.html")


@app.route("/ask_chatbot", methods=["POST"])
def ask_chatbot():
    data = request.get_json()
    message = data.get("message", "").lower()

    symptoms = []

    if "fever" in message:
        symptoms.append("Fever")

    if "cough" in message:
        symptoms.append("Cough")

    if "headache" in message:
        symptoms.append("Headache")

    if "fatigue" in message or "weakness" in message:
        symptoms.append("Fatigue")

    if "chest pain" in message:
        symptoms.append("Chest Pain")

    if "breathing" in message or "shortness of breath" in message:
        symptoms.append("Breathing Difficulty")

    # Disease Analysis

    disease = "General Checkup Recommended"
    confidence = 50

    if "fever" in message and "cough" in message:
        disease = "Flu / COVID-19"
        confidence = 85

    elif "fever" in message and "headache" in message:
        disease = "Viral Fever / Dengue"
        confidence = 80

    elif "headache" in message:
        disease = "Migraine"
        confidence = 75

    elif "cough" in message:
        disease = "Cold / Bronchitis"
        confidence = 70

    # Department

    department = "General Medicine"

    if disease == "Migraine":
        department = "Neurology"

    elif "Chest Pain" in symptoms:
        department = "Cardiology"

    elif disease == "Cold / Bronchitis":
        department = "Pulmonology"

    # Priority

    if "Chest Pain" in symptoms or "Breathing Difficulty" in symptoms:
        priority = "EMERGENCY"

    elif len(symptoms) >= 3:
        priority = "URGENT OPD"

    else:
        priority = "NORMAL CONSULTATION"

    # Diet

    diet = [
        "Drink plenty of water",
        "Eat fruits and vegetables",
        "Avoid junk food"
    ]

    if disease == "Flu / COVID-19":
        diet = [
            "Warm soup",
            "Vitamin C fruits",
            "Protein rich foods"
        ]

    elif disease == "Migraine":
        diet = [
            "Spinach",
            "Nuts",
            "Magnesium rich foods"
        ]

    # Exercise

    exercise = [
        "Light walking",
        "Breathing exercises"
    ]

    # Emergency

    emergency = "No emergency detected."

    if priority == "EMERGENCY":
        emergency = """
Seek immediate medical attention.
Visit emergency department immediately.
"""

    # Follow-up Question

    follow_up = ""

    if "fever" in message:
        follow_up = """
How long have you had fever?

1. Less than 1 day
2. 1-3 days
3. More than 3 days
"""

    elif "cough" in message:
        follow_up = """
Is your cough:

1. Dry cough
2. Wet cough
3. Blood in cough
"""

    reply = f"""
🩺 AI CLINICAL TRIAGE REPORT

Symptoms Detected:
{', '.join(symptoms) if symptoms else 'No symptoms identified'}

Possible Condition:
{disease}

Confidence:
{confidence}%

Priority:
{priority}

Recommended Department:
{department}

Diet Recommendations:
{chr(10).join(['• ' + x for x in diet])}

Exercise Recommendations:
{chr(10).join(['• ' + x for x in exercise])}

Emergency Assessment:
{emergency}

Clinical Explanation:
The prediction is based on the symptom combination provided by the patient.

Follow-up:
{follow_up}
"""

    return jsonify({
        "reply": reply
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)