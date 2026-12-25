import pandas as pd

df = pd.read_csv(
    "datasets/mendeley_cleaned/5_Adoption_By_Industry.csv"
)

print("Dataset shape:", df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nIndustry data:")
print(df.to_string(index=False))

print("\nMissing values:")
print(df.isnull().sum())
industry_long = df.melt(
    id_vars=["Industry Sector", "Key Data Points & Source"],
    var_name="Period",
    value_name="AI_Adoption_Percentage"
)

industry_long["AI_Adoption_Percentage"] *= 100

industry_long["Geography"] = "Global"

industry_long.to_csv(
    "datasets/global_industry_adoption.csv",
    index=False
)

print("\nRestructured industry data:")
print(industry_long.head(10))
print("Dataset shape:", industry_long.shape)
print("Industry dataset saved successfully")
growth = df[["Industry Sector"]].copy()

growth["2022_Percentage"] = df["2022 Adoption %"] * 100

growth["2025_Percentage"] = df["2025 %"] * 100

growth["Growth_Points"] = (
    growth["2025_Percentage"] - growth["2022_Percentage"]
)

growth = growth.sort_values(
    "Growth_Points", ascending=False
)

growth.to_csv(
    "datasets/global_industry_growth.csv",
    index=False
)

print("\nIndustry-wise AI Adoption Growth:")
print(growth.to_string(index=False))
print("Growth analysis saved successfully")
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 8))

plt.barh(
    growth["Industry Sector"],
    growth["Growth_Points"],
    color="steelblue"
)

plt.gca().invert_yaxis()

plt.xlabel("Growth in Percentage Points")
plt.ylabel("Industry Sector")
plt.title("Estimated Global AI Adoption Growth (2022-2025)")

plt.tight_layout()

plt.savefig("global_industry_growth.png", dpi=300)

print("Industry growth graph saved successfully")

plt.show()