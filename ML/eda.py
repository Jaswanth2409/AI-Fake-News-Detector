import pandas as pd
import matplotlib.pyplot as plt

# ==============================
# 1. Load datasets
# ==============================

fake_df = pd.read_csv("dataset/Fake.csv")
true_df = pd.read_csv("dataset/True.csv")

print("Fake News Dataset Shape:", fake_df.shape)
print("Real News Dataset Shape:", true_df.shape)

# ==============================
# 2. Add labels
# ==============================

fake_df["label"] = 0
true_df["label"] = 1

# Combine datasets
df = pd.concat([fake_df, true_df], ignore_index=True)

print("\nCombined Dataset Shape:", df.shape)

# ==============================
# 3. Basic information
# ==============================

print("\nColumns:")
print(df.columns.tolist())

print("\nDataset Information:")
print(df.info())

# ==============================
# 4. Missing values
# ==============================

print("\nMissing Values:")
print(df.isnull().sum())

# ==============================
# 5. Duplicate records
# ==============================

print("\nDuplicate Records:", df.duplicated().sum())

# ==============================
# 6. Class distribution
# ==============================

print("\nClass Distribution:")
print(df["label"].value_counts())

print("\nClass Distribution Percentage:")
print(df["label"].value_counts(normalize=True) * 100)

# ==============================
# 7. Subject distribution
# ==============================

print("\nSubject Distribution:")
print(df["subject"].value_counts())

# ==============================
# 8. Article length
# ==============================

df["text_length"] = df["text"].astype(str).apply(len)

print("\nArticle Length Statistics:")
print(df["text_length"].describe())

# ==============================
# 9. Title length
# ==============================

df["title_length"] = df["title"].astype(str).apply(len)

print("\nTitle Length Statistics:")
print(df["title_length"].describe())

# ==============================
# 10. Date range
# ==============================

print("\nDate Range:")
print("Oldest:", df["date"].min())
print("Newest:", df["date"].max())

# ==============================
# 11. Visualize class distribution
# ==============================

df["label"].value_counts().sort_index().plot(
    kind="bar",
    title="Real vs Fake News Distribution"
)

plt.xlabel("Label (0 = Fake, 1 = Real)")
plt.ylabel("Number of Articles")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# ==============================
# 12. Visualize article lengths
# ==============================

plt.figure(figsize=(10, 5))

plt.hist(
    df[df["label"] == 0]["text_length"],
    bins=50,
    alpha=0.6,
    label="Fake"
)

plt.hist(
    df[df["label"] == 1]["text_length"],
    bins=50,
    alpha=0.6,
    label="Real"
)

plt.xlabel("Article Length")
plt.ylabel("Number of Articles")
plt.title("Article Length Distribution")
plt.legend()
plt.tight_layout()
plt.show()