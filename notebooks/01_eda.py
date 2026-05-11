import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix



# ======================
# 1. LOAD DATA
# ======================

print("\nLoading data...")
df = pd.read_csv("data/creditcard.csv")

print("\n--- Data Preview ---")
print(df.head())

# ======================
# 2. BASIC ANALYSIS
# ======================
print("\n--- Class Distribution ---")
print(df["Class"].value_counts())

print("\n--- Class Distribution (%) ---")
print(df["Class"].value_counts(normalize=True))

print("\n--- Average Amount ---")
print(df.groupby("Class")["Amount"].mean())

print("\n--- Max Amount ---")
print(df.groupby("Class")["Amount"].max())

# ======================
# 3. VISUALIZATION (SAVE, DON'T BLOCK)
# ======================
print("\nGenerating plots...")

sns.countplot(x="Class", data=df)
plt.title("Fraud vs Normal Transactions")
plt.savefig("fraud_count.png")
plt.close()

sns.boxplot(x="Class", y="Amount", data=df)
plt.title("Transaction Amount vs Fraud")
plt.savefig("amount_boxplot.png")
plt.close()

print("Plots saved as images.")

# ======================
# 4. PREPARE DATA
# ======================
print("\nPreparing data...")

X = df.drop("Class", axis=1)
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\n--- Train/Test Split ---")
print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)

# ======================
# 5. MODEL
# ======================
print("\nTraining model... (this may take a few seconds)")

model = LogisticRegression(max_iter=1000, class_weight="balanced")
model.fit(X_train, y_train)

# ======================
# 6. PREDICTION + THRESHOLD TESTING
# ======================
print("\n--- Threshold Comparison ---")

thresholds = [0.5, 0.3, 0.1]

y_probs = model.predict_proba(X_test)[:, 1]

for t in thresholds:
    y_pred = (y_probs > t).astype(int)
    print(f"\nThreshold: {t}")
    print(classification_report(y_test, y_pred))

# ======================
# 7. FINAL EVALUATION (use best threshold)
# ======================
best_threshold = 0.5
y_pred = (y_probs > best_threshold).astype(int)

print("\n--- Confusion Matrix (Final Model) ---")
print(confusion_matrix(y_test, y_pred))

print("\n--- Classification Report (Final Model) ---")
print(classification_report(y_test, y_pred))

# ======================
# 8. RANDOM FOREST MODEL
# ======================
from sklearn.ensemble import RandomForestClassifier

print("\nTraining Random Forest...")

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)

rf_model.fit(X_train, y_train)

# prediction
y_pred_rf = rf_model.predict(X_test)

print("\n--- Random Forest Confusion Matrix ---")
print(confusion_matrix(y_test, y_pred_rf))

print("\n--- Random Forest Classification Report ---")

print(classification_report(y_test, y_pred_rf))

#=========================================================


feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n--- Top Important Features ---")
print(feature_importance.head(10))