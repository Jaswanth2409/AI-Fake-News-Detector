import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# ============================================================
# 1. Configuration
# ============================================================

DATASET_PATH = "external_validation.csv"

MODEL_PATH = "fake_news_model.pkl"

VECTORIZER_PATH = "tfidf_vectorizer.pkl"


# ============================================================
# 2. Load dataset
# ============================================================

df = pd.read_csv(DATASET_PATH)

df = df.dropna(subset=["text", "label"])

df["text"] = df["text"].astype(str)

df["label"] = df["label"].astype(int)


print("\n==============================================")
print("       EXTERNAL THRESHOLD ANALYSIS")
print("==============================================")

print(f"\nTotal articles: {len(df)}")

print(f"Real articles : {(df['label'] == 1).sum()}")

print(f"Fake articles : {(df['label'] == 0).sum()}")


# ============================================================
# 3. Load model and vectorizer
# ============================================================

model = joblib.load(MODEL_PATH)

vectorizer = joblib.load(VECTORIZER_PATH)


# ============================================================
# 4. Transform text
# ============================================================

X = vectorizer.transform(df["text"])

y_true = df["label"].values


# ============================================================
# 5. Predictions and probabilities
# ============================================================

y_pred = model.predict(X)

probabilities = model.predict_proba(X)

confidence = probabilities.max(axis=1)


# ============================================================
# 6. Threshold analysis
# ============================================================

thresholds = [
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95
]


print("\n==============================================")
print("        THRESHOLD COMPARISON")
print("==============================================")

print(
    "\nThreshold | Kept | Uncertain | Accuracy | "
    "Precision | Recall | F1"
)

print("-" * 78)


for threshold in thresholds:

    # Select predictions above threshold
    confident_mask = confidence >= threshold

    y_true_confident = y_true[confident_mask]

    y_pred_confident = y_pred[confident_mask]


    confident_count = len(y_true_confident)

    uncertain_count = len(y_true) - confident_count


    # Skip if no confident predictions
    if confident_count == 0:

        print(
            f"{threshold * 100:>8.0f}% | "
            f"{0:>4} | "
            f"{uncertain_count:>9} | "
            f"N/A"
        )

        continue


    # Metrics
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


    print(
        f"{threshold * 100:>8.0f}% | "
        f"{confident_count:>4} | "
        f"{uncertain_count:>9} | "
        f"{accuracy * 100:>8.2f}% | "
        f"{precision * 100:>9.2f}% | "
        f"{recall * 100:>6.2f}% | "
        f"{f1 * 100:>5.2f}%"
    )


# ============================================================
# 7. Detailed analysis for 70% threshold
# ============================================================

THRESHOLD = 0.70

confident_mask = confidence >= THRESHOLD

y_true_confident = y_true[confident_mask]

y_pred_confident = y_pred[confident_mask]


print("\n==============================================")
print("        70% THRESHOLD ANALYSIS")
print("==============================================")


print(
    f"\nConfident predictions : "
    f"{len(y_true_confident)}"
)

print(
    f"Uncertain predictions : "
    f"{len(y_true) - len(y_true_confident)}"
)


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


    print(
        f"\nAccuracy  : {accuracy * 100:.2f}%"
    )

    print(
        f"Precision : {precision * 100:.2f}%"
    )

    print(
        f"Recall    : {recall * 100:.2f}%"
    )

    print(
        f"F1 Score  : {f1 * 100:.2f}%"
    )


    # Confusion matrix
    cm = confusion_matrix(
        y_true_confident,
        y_pred_confident,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()


    print("\nConfusion Matrix:")

    print(
        f"\n              Predicted"
    )

    print(
        f"             Fake   Real"
    )

    print(
        f"Actual Fake  {tn:>4}   {fp:>4}"
    )

    print(
        f"Actual Real  {fn:>4}   {tp:>4}"
    )


# ============================================================
# 8. Coverage analysis
# ============================================================

coverage = (
    len(y_true_confident) / len(y_true)
) * 100


uncertainty_rate = 100 - coverage


print("\n==============================================")
print("        COVERAGE ANALYSIS")
print("==============================================")


print(
    f"\nCoverage           : {coverage:.2f}%"
)

print(
    f"Uncertainty rate   : {uncertainty_rate:.2f}%"
)


# ============================================================
# 9. Recommendation
# ============================================================

print("\n==============================================")
print("        RECOMMENDATION")
print("==============================================")


print(
    "\nReview the threshold results above."
)

print(
    "A good production threshold should balance "
    "accuracy and prediction coverage."
)

print(
    "\nDo NOT select a threshold based only on "
    "the highest accuracy."
)

print(
    "A threshold that keeps only a few predictions "
    "may achieve high accuracy but provide poor "
    "user coverage."
)


print("\n==============================================")
print("        ANALYSIS COMPLETED")
print("==============================================")