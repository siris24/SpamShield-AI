
import pandas as pd
from pathlib import Path

INPUT_FILE = Path("dataset/enron_spam_data.csv")
OUTPUT_FILE = Path("dataset/cleaned_emails.csv")

print("Loading original email dataset...")

data = pd.read_csv(INPUT_FILE)

print("Original dataset shape:", data.shape)

# Handle missing values
data["Subject"] = data["Subject"].fillna("")
data["Message"] = data["Message"].fillna("")

# Combine subject and message
data["email_text"] = (
    data["Subject"].astype(str).str.strip()
    + " "
    + data["Message"].astype(str).str.strip()
)

# Clean text
data["email_text"] = (
    data["email_text"]
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

# Remove empty emails
data = data[data["email_text"] != ""]

# Remove duplicate emails
data = data.drop_duplicates(
    subset=["email_text", "Spam/Ham"]
)

# Keep only required columns
cleaned_data = data[["email_text", "Spam/Ham"]].copy()

# Normalize labels
cleaned_data["Spam/Ham"] = (
    cleaned_data["Spam/Ham"].str.lower().str.strip()
)

# Keep valid labels only
cleaned_data = cleaned_data[
    cleaned_data["Spam/Ham"].isin(["spam", "ham"])
]

# Reset index
cleaned_data = cleaned_data.reset_index(drop=True)

# Save cleaned dataset
cleaned_data.to_csv(OUTPUT_FILE, index=False)

print("\nDATA CLEANING COMPLETED!")
print("Cleaned dataset shape:", cleaned_data.shape)

print("\nMissing values:")
print(cleaned_data.isnull().sum())

print("\nSpam and Ham distribution:")
print(cleaned_data["Spam/Ham"].value_counts())

print("\nSaved cleaned dataset at:", OUTPUT_FILE)
