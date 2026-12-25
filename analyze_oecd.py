import pandas as pd

df = pd.read_csv("datasets/oecd_cleaned.csv")

print("Dataset shape:", df.shape)

print("\nEconomic activities:")
print(df["Economic activity"].unique())

print("\nAvailable years:")
print(df["Year"].unique())

print("\nEmployment size classes:")
print(df["Employment size class"].unique())

print("\nObservation status:")
print(df["Observation status"].value_counts())

print("\nComplete dataset:")
print(df.to_string(index=False))
industry = df[
    df["Economic activity"] != "Total - all activities"
].copy()

company_size = df[
    (df["Economic activity"] == "Total - all activities") &
    (df["Employment size class"] != "10 or more")
].copy()

industry.to_csv(
    "datasets/oecd_industry_data.csv",
    index=False
)

company_size.to_csv(
    "datasets/oecd_company_size_data.csv",
    index=False
)

print("\nIndustry records:", len(industry))
print("Company size records:", len(company_size))
print("OECD datasets separated successfully")
import matplotlib.pyplot as plt

latest = company_size[
    company_size["Year"] == 2025
].copy()

print("\nCompany Size AI Adoption in 2025:")

print(latest[
    ["Employment size class", "AI_Adoption_Percentage",
     "Observation status"]
].to_string(index=False))

plt.figure(figsize=(8, 5))

plt.bar(
    latest["Employment size class"],
    latest["AI_Adoption_Percentage"]
)

plt.xlabel("Number of Employees")
plt.ylabel("AI Adoption Percentage")
plt.title("OECD AI Adoption by Company Size - 2025")

plt.tight_layout()
plt.savefig("oecd_company_size.png", dpi=300)

print("Company size graph saved successfully")

plt.show()
latest_industry = industry[
    industry["Year"] == 2025
].copy()

latest_industry = latest_industry.sort_values(
    "AI_Adoption_Percentage", ascending=True
)

plt.figure(figsize=(12, 7))

plt.barh(
    latest_industry["Economic activity"],
    latest_industry["AI_Adoption_Percentage"]
)

plt.xlabel("AI Adoption Percentage")
plt.ylabel("Industry")
plt.title("OECD Industry AI Adoption - 2025")

plt.tight_layout()

plt.savefig("oecd_industry_adoption.png", dpi=300)

print("OECD industry graph saved successfully")

plt.show()