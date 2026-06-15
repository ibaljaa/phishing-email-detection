from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import re
import os

MODEL_PATH = "models/models_numeric.joblib"  # تأكدي الملف موجود

app = Flask(__name__, static_folder="static", template_folder="templates")

# تحميل النماذج عند بدء التطبيق
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

data = joblib.load(MODEL_PATH)
rf = data.get("rf")
nb = data.get("nb")
scaler = data.get("scaler")

def extract_features(email_text: str):
    # نفس خصائص التدريب — لازم تكون متطابقة
    num_words = len(email_text.split())
    num_unique_words = len(set(email_text.split()))
    num_links = len(re.findall(r'http[s]?://', email_text))
    num_email_addresses = len(re.findall(r'\S+@\S+', email_text))
    urgent_keywords = ["urgent", "immediately", "verify", "password", "bank", "account", "login", "click"]
    num_urgent_keywords = sum(email_text.lower().count(w) for w in urgent_keywords)
    digit_count = sum(c.isdigit() for c in email_text)
    num_spelling_errors = 0  # خيار لاحق: ربط SpellChecker
    row = [num_words, num_unique_words, num_links, num_email_addresses, num_urgent_keywords, digit_count, num_spelling_errors]
    cols = ["num_words","num_unique_words","num_links","num_email_addresses","num_urgent_keywords","digit_count","num_spelling_errors"]
    return pd.DataFrame([row], columns=cols)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data_json = request.get_json()
    if not data_json or "email_text" not in data_json:
        return jsonify({"error": "No email_text provided"}), 400

    email_text = data_json["email_text"]
    X_df = extract_features(email_text)
    X_scaled = scaler.transform(X_df)

    rf_prob = float(rf.predict_proba(X_scaled)[:,1][0])
    nb_prob = float(nb.predict_proba(X_scaled)[:,1][0])
    hybrid_prob = 0.7 * rf_prob + 0.3 * nb_prob
    label = "PHISHING" if hybrid_prob >= 0.5 else "LEGIT"

    return jsonify({
        "rf_prob": round(rf_prob, 4),
        "nb_prob": round(nb_prob, 4),
        "hybrid_prob": round(hybrid_prob, 4),
        "label": label
    })

if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=5001, use_reloader=False)