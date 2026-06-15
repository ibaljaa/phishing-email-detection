# predict.py
import joblib
import pandas as pd
import re
import numpy as np
import sys

MODEL_PATH = "models/models_numeric.joblib"  # The trained model file path

# ---------- Function to extract features from email text ----------
def extract_features(email_text):
    # Basic engineered features similar to those used in training
    num_words = len(email_text.split())
    num_unique_words = len(set(email_text.split()))
    num_links = len(re.findall(r'http[s]?://', email_text))
    num_email_addresses = len(re.findall(r'\S+@\S+', email_text))
    urgent_keywords = ["urgent", "immediately", "verify", "password", "bank", "account", "login", "click"]
    num_urgent_keywords = sum(email_text.lower().count(word) for word in urgent_keywords)
    digit_count = sum(c.isdigit() for c in email_text)
    num_spelling_errors = 0  # Placeholder for future improvement using spellchecker

    row = [
        num_words,
        num_unique_words,
        num_links,
        num_email_addresses,
        num_urgent_keywords,
        digit_count,
        num_spelling_errors
    ]
    cols = [
        "num_words",
        "num_unique_words",
        "num_links",
        "num_email_addresses",
        "num_urgent_keywords",
        "digit_count",
        "num_spelling_errors"
    ]
    return pd.DataFrame([row], columns=cols)

# ---------- Load trained models and scaler ----------
try:
    data = joblib.load(MODEL_PATH)
except FileNotFoundError:
    print(f"Error: Model file not found at '{MODEL_PATH}'. Make sure you trained and saved the models first.")
    sys.exit(1)

# Expecting 'data' to be a dictionary containing: 'rf', 'nb', and 'scaler'
if isinstance(data, dict):
    rf = data.get("rf")
    nb = data.get("nb")
    scaler = data.get("scaler")
else:
    print("Unexpected model file structure. Expected a dictionary with keys: 'rf', 'nb', and 'scaler'.")
    sys.exit(1)

if rf is None or nb is None or scaler is None:
    print("Missing one or more required objects ('rf', 'nb', 'scaler') in the model file.")
    sys.exit(1)

# ---------- User input ----------
print("Type or paste the email text below. Press Enter twice when done.")
lines = []
while True:
    try:
        line = input()
    except EOFError:
        break
    if line.strip() == "" and lines:  # Stop after an empty line
        break
    lines.append(line)
email_text = "\n".join(lines).strip()

if not email_text:
    print("No email text entered. Exiting.")
    sys.exit(0)

# ---------- Extract and scale features ----------
X_df = extract_features(email_text)
X_scaled = scaler.transform(X_df)

# ---------- Predict probabilities using both models ----------
rf_prob = rf.predict_proba(X_scaled)[:, 1][0]
nb_prob = nb.predict_proba(X_scaled)[:, 1][0]

# ---------- Compute Hybrid weighted result (0.7 RF + 0.3 NB) ----------
rf_weight = 0.7
nb_weight = 0.3
hybrid_prob = rf_weight * rf_prob + nb_weight * nb_prob
prediction = "PHISHING" if hybrid_prob >= 0.5 else "LEGIT"

# ---------- Display final result ----------
print("\n--- Prediction result ---")
print("Model used: HYBRID (Weighted 0.7 RF + 0.3 NB)")
print(f"RandomForest phishing probability: {rf_prob:.3f}")
print(f"NaiveBayes phishing probability:    {nb_prob:.3f}")
print(f"Final (weighted) phishing probability:  {hybrid_prob:.3f}")
print(f"Prediction: {prediction}")
print("-------------------------")