import joblib

model = joblib.load("models/disease_model.pkl")


def predict_disease(
    fever,
    cough,
    headache,
    fatigue,
    sore_throat,
    body_pain,
    nausea,
    breathing_difficulty
):

    symptoms = [[
        fever,
        cough,
        headache,
        fatigue,
        sore_throat,
        body_pain,
        nausea,
        breathing_difficulty
    ]]

    prediction = model.predict(symptoms)[0]

    confidence = max(
        model.predict_proba(symptoms)[0]
    ) * 100

    return prediction, round(confidence, 2)