import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import classification_report, accuracy_score
from imblearn.over_sampling import SMOTE

RANDOM_STATE = 42
DATA_PATH = "data/processed/features_text.csv"   # dataset path
OUT_MODEL_PATH = "models/models_numeric.joblib"  # output path for models

def main():
    print("📥 Loading dataset from:", DATA_PATH)
    df = pd.read_csv(DATA_PATH)
    print("🔹 Dataset shape:", df.shape)
    print("🔹 Columns:", df.columns.tolist())
    if "label" not in df.columns:
        raise SystemExit("❌ Error: 'label' column is missing in the dataset.")

    # Split features and target
    X = df.drop(columns=["label"])
    y = df["label"].astype(int)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print("✅ Train:", X_train.shape, " | Test:", X_test.shape)

    # Balance dataset using SMOTE
    print("⚖️ Applying SMOTE on training data...")
    sm = SMOTE(random_state=RANDOM_STATE)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
    print("🔹 After SMOTE:", y_train_res.value_counts().to_dict())

    # Normalize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_res)
    X_test_scaled = scaler.transform(X_test)

    # Train Random Forest
    print("\n🌳 Training Random Forest...")
    rf = RandomForestClassifier(n_jobs=-1, random_state=RANDOM_STATE)
    rf.fit(X_train_scaled, y_train_res)
    y_pred_rf = rf.predict(X_test_scaled)
    print("\n--- Random Forest Evaluation ---")
    print("Accuracy:", accuracy_score(y_test, y_pred_rf))
    print(classification_report(y_test, y_pred_rf))

    # Train Naive Bayes
    print("\n📊 Training Naive Bayes...")
    nb = GaussianNB()
    nb.fit(X_train_scaled, y_train_res)
    y_pred_nb = nb.predict(X_test_scaled)
    print("\n--- Naive Bayes Evaluation ---")
    print("Accuracy:", accuracy_score(y_test, y_pred_nb))
    print(classification_report(y_test, y_pred_nb))

    # Hybrid (0.7 RF + 0.3 NB)
    print("\n🤝 Calculating Hybrid (0.7 RF + 0.3 NB)...")
    rf_probs = rf.predict_proba(X_test_scaled)[:, 1]
    nb_probs = nb.predict_proba(X_test_scaled)[:, 1]

    hybrid_probs = (0.7 * rf_probs) + (0.3 * nb_probs)
    hybrid_preds = (hybrid_probs >= 0.5).astype(int)

    print("\n--- Hybrid Evaluation ---")
    print("Accuracy:", accuracy_score(y_test, hybrid_preds))
    print(classification_report(y_test, hybrid_preds))

    # Save models
    os.makedirs("models", exist_ok=True)
    joblib.dump({"rf": rf, "nb": nb, "scaler": scaler}, OUT_MODEL_PATH)
    print("\n💾 Models saved at:", OUT_MODEL_PATH)

if __name__ == "__main__":
    main()