import pandas as pd

df = pd.read_csv("datasets/oecd_ai_adoption.csv")

print(df.head())
print(df.shape)
print(df.columns)
print(df.isnull().sum())
print(df.dtypes)
df = df.dropna(axis=1, how="all")

print("After removing empty columns:")
print(df.shape)
df = df[["Reference area", "Economic activity",
         "Employment size class", "TIME_PERIOD",
         "OBS_VALUE", "Unit of measure",
         "Observation status"]]

print(df.head())
print(df.shape)
original = pd.read_csv("datasets/oecd_ai_adoption.csv")

for col in ["Reference area", "Measure", "TIME_PERIOD",
            "Unit of measure", "V7 Breakdowns",
            "Observation status", "UNIT_MULT"]:
    print(col, original[col].unique())
    df = original[["Reference area", "Measure",
               "Economic activity", "Employment size class",
               "TIME_PERIOD", "OBS_VALUE", "Unit of measure",
               "V7 Breakdowns", "Observation status"]].copy()

df = df.rename(columns={
    "TIME_PERIOD": "Year",
    "OBS_VALUE": "AI_Adoption_Percentage"
})

df.to_csv("datasets/oecd_cleaned.csv", index=False)

print("OECD dataset cleaned successfully")
print(df.shape)