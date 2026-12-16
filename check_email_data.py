
import pandas as pd

file_path = "dataset/enron_spam_data.csv"

print("Loading email dataset...")

data = pd.read_csv(file_path)

print("\nDATASET LOADED SUCCESSFULLY!")

print("\nFirst 5 rows:")
print(data.head())

print("\nDataset shape:")
print(data.shape)

print("\nColumn names:")
print(data.columns.tolist())

print("\nMissing values:")
print(data.isnull().sum())

print("\nDataset information:")
print(data.info())

print("\nSpam and Ham distribution:")
print(data["Spam/Ham"].value_counts())
