import pandas as pd

df = pd.read_csv("datasets/imf_ai_adoption_india.csv")

print(df.head())
print(df.shape)
print(df.columns.tolist())
print(df.isnull().sum())
print(df.dtypes)
df = df.dropna(axis=1, how="all")

print("After removing empty columns:")
print(df.shape)
print(df.columns.tolist())
for col in ["COUNTRY", "INDICATOR", "SECTOR",
            "FIRM_SIZE", "TIME_PERIOD", "UNIT",
            "SOURCE_ORG", "FREQ"]:
    print("\n", col)
    print(df[col].unique())

print("\nMissing observation values:")
print(df["OBS_VALUE"].isnull().sum())
summary = df.groupby(
    ["INDICATOR", "UNIT", "FREQ", "SOURCE_ORG"]
)["OBS_VALUE"].agg(["count", "min", "max"])

print(summary.to_string())
for col in ["SHMSG_TOPIC", "GENDER", "AGE",
            "WORK_RELATED", "INDIVIDUAL_TYPE",
            "AI_TECHNOLOGY", "UNIT_MEASURE_DETAIL"]:
    print("\n", col)
    print(df[col].unique())
    df = df.rename(columns={
    "TIME_PERIOD": "Period",
    "OBS_VALUE": "Observation_Value"
})

df.to_csv("datasets/imf_india_cleaned.csv", index=False)

print("IMF dataset cleaned successfully")
print(df.shape)