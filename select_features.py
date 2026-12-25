import pandas as pd

df = pd.read_csv("datasets/imf_india_cleaned.csv")

df = df[
    (df["INDICATOR"] == "Share of Work-related Messages") &
    (df["SOURCE_ORG"] == "OpenAI")
]

summary = df.groupby(
    ["UNIT_MEASURE_DETAIL", "SHMSG_TOPIC",
     "GENDER", "AGE", "WORK_RELATED", "MODEL"],
    dropna=False
).agg(
    Records=("Observation_Value", "count"),
    Months=("Period", "nunique")
)

print(summary.to_string())
overall = df[
    (df["UNIT_MEASURE_DETAIL"] ==
     "Share of messages that are work-related") &
    (df["WORK_RELATED"] == "Work-related")
].copy()

overall = overall[["Period", "Observation_Value"]]
overall = overall.sort_values("Period")

print(overall.to_string(index=False))
print("Total records:", len(overall))
overall = overall.reset_index(drop=True)

overall["Month_Index"] = range(1, len(overall) + 1)

overall = overall.rename(columns={
    "Observation_Value": "Work_Related_Percentage"
})

overall.to_csv(
    "datasets/imf_regression_data.csv",
    index=False
)

print(overall.to_string(index=False))
print("Regression dataset saved successfully")