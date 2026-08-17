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


# ============================================================
# 1. Load external validation dataset
# ============================================================

DATASET_PATH = "external_validation.csv"

df = pd.read_csv(DATASET_PATH)


# ============================================================
# 2. Validate dataset columns
# ============================================================

required_columns = ["text", "label"]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(
            f"Missing required column: {column}"
        )


# Remove empty articles
df = df.dropna(subset=["text", "label"])

df["text"] = df["text"].astype(str)

df["label"] = df["label"].astype(int)


print("\n==============================================")
print("        EXTERNAL VALIDATION DATASET")
print("==============================================")

print(
    f"\nTotal articles: {len(df)}"
)

print(
    f"Real articles : {(df['label'] == 1).sum()}"
)

print(
    f"Fake articles : {(df['label'] == 0).sum()}"
)


# ============================================================
# 3. Load trained model and TF-IDF vectorizer
# ============================================================

MODEL_PATH = "fake_news_model.pkl"

VECTORIZER_PATH = "tfidf_vectorizer.pkl"


model = joblib.load(MODEL_PATH)

vectorizer = joblib.load(VECTORIZER_PATH)


# ============================================================
# 4. Transform external articles
# ============================================================

X = vectorizer.transform(df["text"])

y_true = df["label"].values


# ============================================================
# 5. Generate predictions
# ============================================================

y_pred = model.predict(X)

probabilities = model.predict_proba(X)


# ============================================================
# 6. Calculate confidence
# ============================================================

confidence = probabilities.max(axis=1)


# ============================================================
# 7. Apply confidence threshold
# ============================================================

CONFIDENCE_THRESHOLD = 0.70


results = []


for i in range(len(df)):

    actual = y_true[i]

    prediction = y_pred[i]

    confidence_value = confidence[i]


    if confidence_value < CONFIDENCE_THRESHOLD:

        predicted_label = "Uncertain"

    elif prediction == 0:

        predicted_label = "Fake"

    else:

        predicted_label = "Real"


    actual_label = (
        "Fake"
        if actual == 0
        else "Real"
    )


    results.append({

        "actual": actual_label,

        "prediction": predicted_label,

        "confidence": round(
            confidence_value * 100,
            2
        )

    })


# ============================================================
# 8. Display individual predictions
# ============================================================

print("\n==============================================")
print("        ARTICLE-LEVEL RESULTS")
print("==============================================")

print(
    "\nArticle | Actual | Prediction | Confidence"
)

print("-" * 60)


for index, result in enumerate(results):

    print(
        f"{index + 1:>7} | "
        f"{result['actual']:<6} | "
        f"{result['prediction']:<10} | "
        f"{result['confidence']:.2f}%"
    )


# ============================================================
# 9. Calculate confident predictions only
# ============================================================

confident_mask = confidence >= CONFIDENCE_THRESHOLD


y_true_confident = y_true[confident_mask]

y_pred_confident = y_pred[confident_mask]


if len(y_true_confident) > 0:

    accuracy = accuracy_score(
        y_true_confident,
        y_pred_confident
    )

    precision = precision_score(
        y_true_confident,
        y_pred_confident,
        pos_label=1,
        zero_division=0
    )

    recall = recall_score(
        y_true_confident,
        y_pred_confident,
        pos_label=1,
        zero_division=0
    )

    f1 = f1_score(
        y_true_confident,
        y_pred_confident,
        pos_label=1,
        zero_division=0
    )

else:

    accuracy = 0
    precision = 0
    recall = 0
    f1 = 0


# ============================================================
# 10. Confusion Matrix
# ============================================================

if len(y_true_confident) > 0:

    cm = confusion_matrix(
        y_true_confident,
        y_pred_confident,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

else:

    tn = fp = fn = tp = 0


# ============================================================
# 11. Error rates
# ============================================================

if (fp + tn) > 0:

    false_positive_rate = (
        fp / (fp + tn)
    ) * 100

else:

    false_positive_rate = 0


if (fn + tp) > 0:

    false_negative_rate = (
        fn / (fn + tp)
    ) * 100

else:

    false_negative_rate = 0


# ============================================================
# 12. Uncertain rate
# ============================================================

uncertain_count = (
    ~confident_mask
).sum()


uncertain_rate = (
    uncertain_count / len(df)
) * 100


# ============================================================
# 13. Display final metrics
# ============================================================

print("\n==============================================")
print("        EXTERNAL VALIDATION RESULTS")
print("==============================================")

print(
    f"\nTotal articles          : {len(df)}"
)

print(
    f"Confident predictions   : {confident_mask.sum()}"
)

print(
    f"Uncertain predictions   : {uncertain_count}"
)

print(
    f"Uncertain rate          : "
    f"{uncertain_rate:.2f}%"
)


print(
    f"\nAccuracy                : "
    f"{accuracy * 100:.2f}%"
)

print(
    f"Precision               : "
    f"{precision * 100:.2f}%"
)

print(
    f"Recall                  : "
    f"{recall * 100:.2f}%"
)

print(
    f"F1 Score                : "
    f"{f1 * 100:.2f}%"
)

print(
    f"False Positive Rate     : "
    f"{false_positive_rate:.2f}%"
)

print(
    f"False Negative Rate     : "
    f"{false_negative_rate:.2f}%"
)


# ============================================================
# 14. Confusion Matrix
# ============================================================

print("\n==============================================")
print("        CONFUSION MATRIX")
print("==============================================")

print(
    "\n              Predicted"
)

print(
    "             Fake   Real"
)

print(
    f"Actual Fake  {tn:>4}   {fp:>4}"
)

print(
    f"Actual Real  {fn:>4}   {tp:>4}"
)


# ============================================================
# 15. Classification report
# ============================================================

if len(y_true_confident) > 0:

    print("\n==============================================")
    print("        CLASSIFICATION REPORT")
    print("==============================================")

    print(
        classification_report(
            y_true_confident,
            y_pred_confident,
            target_names=["Fake", "Real"],
            zero_division=0
        )
    )


print("\n==============================================")
print("        EXTERNAL VALIDATION COMPLETED")
print("==============================================")