import pandas as pd
from pathlib import Path

folder = Path.home() / "Downloads" / "assets-download"

file = next(
    p for p in folder.rglob("India-2025-full-data.dta")
    if p.is_file()
)

print("Dataset File:", file)

with pd.read_stata(file, iterator=True) as reader:
    labels = reader.variable_labels()
    df = reader.read()

print("Dataset Shape:", df.shape)

print("\nImportant Columns:")

keywords = [
    "industry", "sector", "isic",
    "activity", "firmid", "weight"
]

for column, description in labels.items():
    if any(word in description.lower() for word in keywords):
        print(column, ":", description)