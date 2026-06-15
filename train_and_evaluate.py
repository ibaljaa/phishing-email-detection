# train_and_evaluate.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

# ====== 1) اختر مسار ملف البيانات هنا ======
DATA_PATH = "data/processed/features_text.csv"   

def load_and_inspect(path):
    print("Loading:", path)
    df = pd.read_csv(path)
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())
    return df

def prepare_X_y(df):
    # نحاول أن نكتشف عمود الـ label تلقائياً
    label_cols = [c for c in df.columns if c.lower() == "label" or c.lower().endswith("_label")]
    if not label_cols:
        raise ValueError("No 'label' column found in dataframe. Please check column names.")
    label_col = label_cols[0]
    X = df.drop(columns=[label_col])
    y = df[label_col].astype(int)
    return X, y

def evaluate_model(name, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    print(f"\n--- {name} ---")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")
    print(classification_report(y_true, y_pred, zero_division=0))

def main():
    df = load_and_inspect(DATA_PATH)

    # إذا الملف يحتوي نصوص بدلاً من مميزات رقمية، يجب تعديل هذا الجزء لإستخراج TF-IDF
    # لكن لأننا نستخدم features_text.csv فهو يفترض يحتوي أعمدة رقمية جاهزة.
    X, y = prepare_X_y(df)
    # تقسيم البيانات
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print("Train shape:", X_train.shape, "Test shape:", X_test.shape)

    # قياس و معيارية الميزات
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # تدريب Random Forest
    rf = RandomForestClassifier(n_jobs=-1, random_state=42)
    rf.fit(X_train_scaled, y_train)
    rf_pred = rf.predict(X_test_scaled)
    rf_proba = rf.predict_proba(X_test_scaled)[:, 1]

    # تدريب Naive Bayes (Gaussian على الـ numeric features)
    nb = GaussianNB()
    nb.fit(X_train_scaled, y_train)
    nb_pred = nb.predict(X_test_scaled)
    nb_proba = nb.predict_proba(X_test_scaled)[:, 1]

    # Hybrid weighted (0.7 RF + 0.3 NB)
    hybrid_proba = 0.7 * rf_proba + 0.3 * nb_proba
    hybrid_pred = (hybrid_proba >= 0.5).astype(int)

    # تقييم كل موديل
    evaluate_model("Random Forest", y_test, rf_pred)
    evaluate_model("Naive Bayes", y_test, nb_pred)
    evaluate_model("Hybrid (0.7 RF + 0.3 NB)", y_test, hybrid_pred)

    # احفظ الموديلات والـ scaler لو حبيتي (تفعلي joblib.save هنا)
    import joblib
    joblib.dump({"rf": rf, "nb": nb, "scaler": scaler}, "models/models_numeric.joblib")
    print("\nSaved models to models/models_numeric.joblib")

if __name__ == "__main__":
    main()