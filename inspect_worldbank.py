import pandas as pd
from pathlib import Path

folder = Path.home() / "Downloads" / "assets-download"

file = folder / "WBES-OS_India2026_Data" / "India-2026-AI follow-up data.dta"

df = pd.read_stata(file)

columns = [
    "ai_adopt1",
    "ai_b5a",
    "stratificationsectorname",
    "e1a",
    "wt"
]

print("Dataset Shape:", df.shape)

for column in columns:
    print("\nColumn:", column)
    print("Data Type:", df[column].dtype)
    print("Missing Values:", df[column].isna().sum())
    print("Unique Values:", df[column].nunique())
    print(df[column].value_counts(dropna=False).head(30))