import pandas as pd
from pathlib import Path

folder = Path("datasets/mendeley_ai_trends")

for file in sorted(folder.rglob("*.csv")):

    if file.name.startswith("1_"):
        df = pd.read_csv(file, skiprows=3)
    else:
        df = pd.read_csv(file, skiprows=2)

    print("\nFile:", file.name)
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print(df.to_string(index=False))
    print("Missing values:")
    print(df.isnull().sum())
    print("Duplicate rows:", df.duplicated().sum())