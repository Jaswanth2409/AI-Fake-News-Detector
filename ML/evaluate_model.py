import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from sklearn.model_selection import train_test_split


# ============================================================
# 1. Load dataset
# ============================================================

df = pd.read_csv("dataset/processed_news.csv")

X = df["clean_content"]
y = df["label"]


# ============================================================
# 2. Load trained model and vectorizer
# ============================================================

model = joblib.load("fake_news_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")


# ============================================================
# 3. Create the same test split used during training
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ============================================================
# 4. Transform test data
# ============================================================

X_test_tfidf = vectorizer.transform(X_test)


# ============================================================
# 5. Predictions
# ============================================================

y_pred = model.predict(X_test_tfidf)


# ============================================================
# 6. Calculate metrics
# ============================================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    pos_label=1
)

recall = recall_score(
    y_test,
    y_pred,
    pos_label=1
)

f1 = f1_score(
    y_test,
    y_pred,
    pos_label=1
)


# ============================================================
# 7. Display results
# ============================================================

print("\n========================================")
print("        MODEL VALIDATION RESULTS")
print("========================================")

print(f"\nAccuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1 Score  : {f1 * 100:.2f}%")


# ============================================================
# 8. Classification report
# ============================================================

print("\n========================================")
print("        CLASSIFICATION REPORT")
print("========================================")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Fake", "Real"]
    )
)


# ============================================================
# 9. Confusion Matrix
# ============================================================

cm = confusion_matrix(y_test, y_pred)

print("\n========================================")
print("        CONFUSION MATRIX")
print("========================================")

print(cm)


# ============================================================
# 10. Error analysis
# ============================================================

fake_actual = cm[0][0] + cm[0][1]
real_actual = cm[1][0] + cm[1][1]

fake_predicted_as_real = cm[0][1]
real_predicted_as_fake = cm[1][0]


print("\n========================================")
print("        ERROR ANALYSIS")
print("========================================")

print(
    "Fake articles predicted as Real:",
    fake_predicted_as_real
)

print(
    "Real articles predicted as Fake:",
    real_predicted_as_fake
)


# False Positive Rate
# Real → Fake

false_positive_rate = (
    real_predicted_as_fake / real_actual
) * 100


# False Negative Rate
# Fake → Real

false_negative_rate = (
    fake_predicted_as_real / fake_actual
) * 100


print(
    f"\nFalse Positive Rate : {false_positive_rate:.2f}%"
)

print(
    f"False Negative Rate : {false_negative_rate:.2f}%"
)


print("\n========================================")
print("        VALIDATION COMPLETED")
print("========================================")