import pandas as pd
from sklearn.model_selection import train_test_split

# ✅ 1. Load dataset
file_path = "data/raw/email_phishing_data.csv"
df = pd.read_csv(file_path)

print(f"✅ Loaded: {file_path}")
print(f"Shape (rows, cols): {df.shape}\n")

print("Columns:\n", df.columns.tolist(), "\n")

# ✅ 2. Check class distribution
label_col = "label"
print("--- Original Label Distribution ---")
print(df[label_col].value_counts())

# ✅ 3. Balance dataset (make phishing = legitimate)
phishing = df[df[label_col] == 1]
legit = df[df[label_col] == 0]

min_size = min(len(phishing), len(legit))

phishing_balanced = phishing.sample(n=min_size, random_state=42)
legit_balanced = legit.sample(n=min_size, random_state=42)

df_balanced = pd.concat([phishing_balanced, legit_balanced]).sample(frac=1, random_state=42)

print("\n✅ Balanced dataset created!")
print("New shape:", df_balanced.shape)
print(df_balanced[label_col].value_counts(), "\n")

# ✅ 4. Split dataset into Train/Test
X = df_balanced.drop(columns=[label_col])
y = df_balanced[label_col]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("✅ Dataset split done!")
print("Training set shape:", X_train.shape)
print("Testing set shape:", X_test.shape)

print("\nLabel distribution in train:\n", y_train.value_counts(normalize=True))
print("\nLabel distribution in test:\n", y_test.value_counts(normalize=True))