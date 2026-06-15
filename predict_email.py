import joblib
import pandas as pd
from src.feature_extraction import extract_engineered_features_simple

# تحميل النماذج
data = joblib.load("models/models_numeric.joblib")
rf = data["rf"]
nb = data["nb"]
scaler = data["scaler"]

numeric_columns = [
    "num_words", "num_unique_words", "num_links", "num_email_addresses",
    "num_urgent_keywords", "digit_count", "num_spelling_errors"
]

print("Paste the email text (end input with Ctrl+D on mac/linux or Ctrl+Z then Enter on Windows):")
email_text = ""
try:
    while True:
        line = input()
        email_text += line + "\n"
except EOFError:
    pass

# استخراج المزايا
feats = extract_engineered_features_simple(email_text)
X_df = pd.DataFrame([feats], columns=numeric_columns)
X_scaled = scaler.transform(X_df)

# التنبؤ بالاحتمالات
rf_prob = rf.predict_proba(X_scaled)[:, 1][0]
nb_prob = nb.predict_proba(X_scaled)[:, 1][0]

# Hybrid weighted (0.7 RF + 0.3 NB)
hybrid_prob = (0.7 * rf_prob) + (0.3 * nb_prob)
prediction = "PHISHING" if hybrid_prob >= 0.5 else "LEGIT"

print("\n--- Prediction result ---")
print("Model used: HYBRID (Weighted 0.7 RF + 0.3 NB)")
print(f"RandomForest phishing probability: {rf_prob:.3f}")
print(f"NaiveBayes phishing probability:    {nb_prob:.3f}")
print(f"Final (weighted) phishing probability:  {hybrid_prob:.3f}")
print(f"Prediction: {prediction}")
print("-------------------------")