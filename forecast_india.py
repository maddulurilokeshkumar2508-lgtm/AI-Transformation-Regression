import pandas as pd

df = pd.read_csv("datasets/imf_regression_data.csv")

df = df.sort_values("Month_Index")

last_value = df["Work_Related_Percentage"].iloc[-1]

forecast = pd.DataFrame({
    "Period": ["2026-M07", "2026-M08", "2026-M09"],
    "Predicted_Percentage": [last_value] * 3
})

forecast.to_csv(
    "datasets/india_ai_forecast.csv",
    index=False
)

print(forecast.to_string(index=False))
print("India AI forecast saved successfully")