import pandas as pd
import joblib

from sklearn.model_selection import train_test_split


# ============================================================
# 1. Load dataset
# ============================================================

df = pd.read_csv("dataset/processed_news.csv")

X = df["clean_content"]
y = df["label"]


# ============================================================
# 2. Load model and TF-IDF vectorizer
# ============================================================

model = joblib.load("fake_news_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")


# ============================================================
# 3. Create test set
# ============================================================

_, X_test, _, y_test = train_test_split(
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
# 5. Get probabilities
# ============================================================

probabilities = model.predict_proba(X_test_tfidf)

max_confidence = probabilities.max(axis=1)

predictions = model.predict(X_test_tfidf)


# ============================================================
# 6. Check whether predictions are correct
# ============================================================

correct = predictions == y_test.values


# ============================================================
# 7. Confidence threshold analysis
# ============================================================

thresholds = [
    50,
    55,
    60,
    65,
    70,
    75,
    80,
    85,
    90,
    95
]


print("\n==============================================")
print("        CONFIDENCE THRESHOLD ANALYSIS")
print("==============================================")

print(
    f"\nTotal test samples: {len(y_test)}"
)


print(
    "\nThreshold | Samples Kept | Correct | "
    "Incorrect | Accuracy"
)

print("-" * 65)


for threshold in thresholds:

    threshold_decimal = threshold / 100

    selected = max_confidence >= threshold_decimal

    selected_count = selected.sum()

    if selected_count == 0:
        continue

    selected_correct = correct[selected].sum()

    selected_incorrect = selected_count - selected_correct

    accuracy = (
        selected_correct / selected_count
    ) * 100

    print(
        f"{threshold:>8}% | "
        f"{selected_count:>12} | "
        f"{selected_correct:>7} | "
        f"{selected_incorrect:>9} | "
        f"{accuracy:>8.2f}%"
    )


# ============================================================
# 8. Confidence distribution
# ============================================================

print("\n==============================================")
print("        CONFIDENCE DISTRIBUTION")
print("==============================================")


ranges = [
    (50, 60),
    (60, 70),
    (70, 80),
    (80, 90),
    (90, 95),
    (95, 100)
]


for lower, upper in ranges:

    lower_decimal = lower / 100
    upper_decimal = upper / 100

    if upper == 100:

        selected = (
            (max_confidence >= lower_decimal)
            & (max_confidence <= upper_decimal)
        )

    else:

        selected = (
            (max_confidence >= lower_decimal)
            & (max_confidence < upper_decimal)
        )

    count = selected.sum()

    if count == 0:
        accuracy = 0

    else:
        accuracy = (
            correct[selected].sum()
            / count
        ) * 100

    print(
        f"{lower:>2}% - {upper:>3}% : "
        f"{count:>5} samples | "
        f"Accuracy: {accuracy:.2f}%"
    )


# ============================================================
# 9. Current 70% threshold analysis
# ============================================================

threshold = 0.70

selected = max_confidence >= threshold

selected_count = selected.sum()

uncertain_count = (~selected).sum()

selected_correct = correct[selected].sum()

selected_incorrect = (
    selected_count - selected_correct
)


if selected_count > 0:

    selected_accuracy = (
        selected_correct
        / selected_count
    ) * 100

else:

    selected_accuracy = 0


print("\n==============================================")
print("        70% THRESHOLD SUMMARY")
print("==============================================")

print(
    f"Confident predictions : {selected_count}"
)

print(
    f"Uncertain predictions : {uncertain_count}"
)

print(
    f"Confident accuracy    : "
    f"{selected_accuracy:.2f}%"
)

print(
    f"Confident errors      : "
    f"{selected_incorrect}"
)


print("\n==============================================")
print("        ANALYSIS COMPLETED")
print("==============================================")