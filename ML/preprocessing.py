import pandas as pd
import re

# ============================================
# 1. Load datasets
# ============================================

fake_df = pd.read_csv("dataset/Fake.csv")
true_df = pd.read_csv("dataset/True.csv")

print("Fake articles:", len(fake_df))
print("Real articles:", len(true_df))


# ============================================
# 2. Add labels
# ============================================

fake_df["label"] = 0
true_df["label"] = 1


# ============================================
# 3. Combine datasets
# ============================================

df = pd.concat(
    [fake_df, true_df],
    ignore_index=True
)

print("Before preprocessing:", df.shape)


# ============================================
# 4. Remove duplicate articles
# ============================================

df = df.drop_duplicates(
    subset=["title", "text"]
)

print("After removing duplicates:", df.shape)


# ============================================
# 5. Remove empty text/title
# ============================================

df["title"] = df["title"].fillna("")
df["text"] = df["text"].fillna("")

df = df[
    (df["title"].str.strip() != "") &
    (df["text"].str.strip() != "")
]

print("After removing empty articles:", df.shape)


# ============================================
# 6. Combine title + article text
# ============================================

df["content"] = (
    df["title"] + " " + df["text"]
)


# ============================================
# 7. Text cleaning function
# ============================================

def clean_text(text):

    text = str(text)

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", " ", text)

    # Remove HTML tags
    text = re.sub(r"<.*?>", " ", text)

    # Remove special characters
    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ============================================
# 8. Clean content
# ============================================

df["clean_content"] = df["content"].apply(clean_text)


# ============================================
# 9. Keep only required columns
# ============================================

processed_df = df[
    ["clean_content", "label"]
].copy()


# ============================================
# 10. Remove empty cleaned content
# ============================================

processed_df = processed_df[
    processed_df["clean_content"].str.strip() != ""
]


# ============================================
# 11. Shuffle dataset
# ============================================

processed_df = processed_df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)


# ============================================
# 12. Save processed dataset
# ============================================

processed_df.to_csv(
    "dataset/processed_news.csv",
    index=False
)


# ============================================
# 13. Final information
# ============================================

print("\n================================")
print("PREPROCESSING COMPLETE")
print("================================")

print("Final dataset shape:")
print(processed_df.shape)

print("\nClass distribution:")
print(processed_df["label"].value_counts())

print("\nColumns:")
print(processed_df.columns.tolist())

print("\nFirst 5 rows:")
print(processed_df.head())

print("\nSaved as:")
print("dataset/processed_news.csv")