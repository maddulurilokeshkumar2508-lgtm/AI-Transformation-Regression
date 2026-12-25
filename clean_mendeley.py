import pandas as pd
from pathlib import Path

folder = Path("datasets/mendeley_ai_trends")
output = Path("datasets/mendeley_cleaned")

output.mkdir(exist_ok=True)

for file in sorted(folder.rglob("*.csv")):

    if file.name.startswith("1_"):
        df = pd.read_csv(file, skiprows=3)
    else:
        df = pd.read_csv(file, skiprows=2)

    df = df.dropna(subset=[df.columns[1]])

    df.to_csv(output / file.name, index=False)

    print(file.name, df.shape)

print("All Mendeley datasets cleaned successfully")