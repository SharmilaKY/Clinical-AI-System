iimport pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ==============================
# LOAD DATASET
# ==============================

df = pd.read_csv("disease_data.csv")

X = df.drop("disease", axis=1)
y = df["disease"]

# ==============================
# TRAIN TEST SPLIT
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# ==============================
# MODEL
# ==============================

model = RandomForestClassifier(
    n_estimators=150,
    random_state=42
)

model.fit(X_train, y_train)

# ==============================
# EVALUATION
# ==============================

pred = model.predict(X_test)

accuracy = accuracy_score(y_test, pred)

print("Accuracy:", accuracy)

# ==============================
# SAVE MODEL
# ==============================

joblib.dump(model, "models/disease_model.pkl")

print("Model saved successfully!")