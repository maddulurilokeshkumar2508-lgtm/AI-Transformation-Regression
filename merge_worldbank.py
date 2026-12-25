
from pathlib import Path
from zipfile import ZipFile, is_zipfile
import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. Load World Bank datasets

folder = Path.home() / "Downloads" / "assets-download"

def locate(name):
    matches = [
        p for p in folder.rglob(name)
        if p.is_file()
    ]

    if len(matches) != 1:
        raise ValueError(
            f"Expected one {name}; found {len(matches)}"
        )

    return matches[0]


df_2025 = pd.read_stata(
    locate("India-2025-full-data.dta")
)

df_2026 = pd.read_stata(
    locate("India-2026-AI follow-up data.dta")
)

# 2. Merge datasets

industry = df_2025[
    ["idstd", "a4a", "d1a2_v4"]
].copy()

ai = df_2026[
    [
        "idstd",
        "ai_adopt1",
        "ai_b5a",
        "e1a",
        "wt",
        "stratificationsectorname"
    ]
].copy()

merged = ai.merge(
    industry,
    on="idstd",
    how="left",
    validate="one_to_one",
    indicator=True
)

print("Merged Dataset Shape:", merged.shape)

print("\nMatching Status:")
print(merged["_merge"].value_counts())

print("\nIndustry Categories:")
print(merged["a4a"].value_counts())

print("\nMissing Industry Values:")
print(merged["a4a"].isna().sum())

print("\nMissing ISIC Codes:")
print(merged["d1a2_v4"].isna().sum())

print("\nAI Adoption Status:")
print(merged["ai_adopt1"].value_counts())

assert merged["_merge"].eq("both").all()
assert merged["a4a"].notna().all()
assert merged["ai_adopt1"].isin([0, 1]).all()

merged["wt"] = merged["wt"].astype("float64")

assert np.isfinite(merged["wt"]).all()
assert (merged["wt"] > 0).all()

# 3. Industry-wise weighted AI adoption

merged["Weighted_AI"] = (
    merged["ai_adopt1"] * merged["wt"]
)

summary = merged.groupby(
    "a4a", observed=True
).agg(
    Total_Companies=("ai_adopt1", "size"),
    AI_Adopters=("ai_adopt1", "sum"),
    Total_Weight=("wt", "sum"),
    AI_Weight=("Weighted_AI", "sum")
)

summary["AI_Adoption_Percentage"] = (
    summary["AI_Adopters"]
    / summary["Total_Companies"] * 100
)

summary["Weighted_Adoption_Percentage"] = (
    summary["AI_Weight"]
    / summary["Total_Weight"] * 100
)

summary = summary.sort_values(
    "Weighted_Adoption_Percentage",
    ascending=False
)

print("\nIndustry-wise AI Adoption:")
print(summary.round(2).to_string())

# 4. Historical adoption dates

merged["Adoption_Date"] = pd.to_datetime(
    merged["ai_b5a"].astype("string"),
    format="%B %Y",
    errors="coerce"
)

merged["Adoption_Year"] = (
    merged["Adoption_Date"].dt.year
)

adopters = merged[merged["ai_adopt1"] == 1]

print("\nAdopters with Missing Dates:")
print(adopters["Adoption_Date"].isna().sum())

assert adopters["Adoption_Date"].notna().all()

print("\nNew AI Adopters by Year:")
print(
    adopters["Adoption_Year"]
    .value_counts()
    .sort_index()
)

print("\nHistorical Industry-wise Adoption:")
print(pd.crosstab(
    adopters["a4a"],
    adopters["Adoption_Year"]
))

# 5. Reconstruct monthly adoption history

months = pd.date_range(
    start="2023-01-01",
    end="2025-12-01",
    freq="MS"
)

records = []

for industry, group in merged.groupby(
    "a4a", observed=True
):

    total_weight = group["wt"].sum()

    for month in months:

        adopted = group[
            (group["ai_adopt1"] == 1)
            & (group["Adoption_Date"] <= month)
        ]

        percentage = (
            adopted["wt"].sum()
            / total_weight * 100
        )

        records.append({
            "Industry": industry,
            "Month": month,
            "Cumulative_Adoption_Percentage": percentage
        })

historical_monthly = pd.DataFrame(records)

historical_monthly = historical_monthly.sort_values(
    ["Industry", "Month"]
).reset_index(drop=True)

print("\nMonthly Dataset Shape:")
print(historical_monthly.shape)

print("\nIT Industry Historical Adoption:")
print(
    historical_monthly[
        historical_monthly["Industry"]
        == "IT & IT Services"
    ].to_string(index=False)
)

# 6. Dataset validation

col = "Cumulative_Adoption_Percentage"

duplicates = historical_monthly.duplicated(
    ["Industry", "Month"]
).sum()

valid_range = historical_monthly[col].between(
    0, 100
).all()

changes = historical_monthly.groupby(
    "Industry"
)[col].diff()

decreasing = (changes < -0.0001).sum()

print("\nDataset Validation:")
print("Duplicate Records:", duplicates)
print("Valid Percentage Range:", valid_range)
print("Decreasing Adoption Records:", decreasing)

print("\nMissing Values:")
print(historical_monthly.isna().sum())

print("\nRecords Per Industry:")
print(historical_monthly.groupby("Industry").size())

assert duplicates == 0
assert valid_range
assert decreasing == 0

assert historical_monthly.groupby(
    "Industry"
).size().eq(36).all()

# 7. Feature engineering

historical_monthly["Year"] = (
    historical_monthly["Month"].dt.year
)

historical_monthly["Month_Number"] = (
    historical_monthly["Month"].dt.month
)

historical_monthly["Month_Index"] = (
    (historical_monthly["Year"] - 2023) * 12
    + historical_monthly["Month_Number"]
)

print("\nRegression Dataset Shape:")
print(historical_monthly.shape)

print("\nRegression Dataset Columns:")
print(historical_monthly.columns.tolist())

# 8. Training and testing split

train = historical_monthly[
    historical_monthly["Month_Index"] <= 30
].copy()

test = historical_monthly[
    historical_monthly["Month_Index"] > 30
].copy()

X_train = train[["Industry", "Month_Index"]]
X_test = test[["Industry", "Month_Index"]]

y_train = train[col]
y_test = test[col]

print("\nTraining Dataset Shape:", train.shape)
print("Testing Dataset Shape:", test.shape)

print("\nTraining Period:")
print(train["Month"].min(), "to", train["Month"].max())

print("\nTesting Period:")
print(test["Month"].min(), "to", test["Month"].max())

# 9. Train four models

model_names = [
    "Linear Regression",
    "Baseline Model",
    "Polynomial Regression",
    "Bounded Growth Model"
]

results = {
    name: [] for name in model_names
}

for industry in train["Industry"].unique():

    train_ind = train[
        train["Industry"] == industry
    ]

    test_ind = test[
        test["Industry"] == industry
    ]

    X = train_ind[["Month_Index"]]
    y = train_ind[col]

    Xt = test_ind[["Month_Index"]]
    actual = test_ind[col]

    # Linear Regression

    linear = LinearRegression()
    linear.fit(X, y)

    linear_pred = linear.predict(Xt)

    # Baseline Model

    last_value = y.iloc[-1]

    baseline_pred = np.full(
        len(test_ind), last_value
    )

    # Polynomial Regression

    poly = PolynomialFeatures(
        degree=2,
        include_bias=False
    )

    X_poly = poly.fit_transform(X)
    Xt_poly = poly.transform(Xt)

    polynomial = LinearRegression()
    polynomial.fit(X_poly, y)

    polynomial_pred = polynomial.predict(Xt_poly)

    # Bounded Growth Model

    first_value = y.iloc[-6]

    remaining_start = max(
        100 - first_value, 0.0001
    )

    remaining_end = max(
        100 - last_value, 0.0001
    )

    growth_rate = 1 - (
        remaining_end / remaining_start
    ) ** (1 / 5)

    growth_rate = np.clip(
        growth_rate, 0, 1
    )

    future_months = np.arange(
        1, len(test_ind) + 1
    )

    bounded_pred = 100 - (
        (100 - last_value)
        * (1 - growth_rate) ** future_months
    )

    predictions = [
        linear_pred,
        baseline_pred,
        polynomial_pred,
        bounded_pred
    ]

    # Evaluate all models

    for model_name, pred in zip(
        model_names, predictions
    ):

        results[model_name].append({
            "Industry": industry,
            "MAE": mean_absolute_error(
                actual, pred
            ),
            "RMSE": np.sqrt(
                mean_squared_error(actual, pred)
            ),
            "R2": r2_score(actual, pred)
        })

# 10. Model performance

linear_results = pd.DataFrame(
    results["Linear Regression"]
)

baseline_results = pd.DataFrame(
    results["Baseline Model"]
)

polynomial_results = pd.DataFrame(
    results["Polynomial Regression"]
)

bounded_results = pd.DataFrame(
    results["Bounded Growth Model"]
)

comparison = []

for name in model_names:

    table = pd.DataFrame(results[name])

    print(f"\n{name} Results:")
    print(table.round(4).to_string(index=False))

    print("\nAverage Performance:")
    print(table[["MAE", "RMSE", "R2"]].mean())

    comparison.append({
        "Model": name,
        "MAE": table["MAE"].mean(),
        "RMSE": table["RMSE"].mean()
    })

# 11. Final model comparison

model_comparison = pd.DataFrame(comparison)

model_comparison = model_comparison.sort_values(
    "MAE"
)

print("\nFinal Model Comparison:")
print(
    model_comparison.round(4)
    .to_string(index=False)
)

print("\nBest Model by MAE:")
print(model_comparison.loc[
    model_comparison["MAE"].idxmin(),
    "Model"
])

print("\nBest Model by RMSE:")
print(model_comparison.loc[
    model_comparison["RMSE"].idxmin(),
    "Model"
])

# 12. Survey date verification

survey_dates = pd.to_datetime({

    "year": pd.to_numeric(
        df_2026["start_year"].astype("string"),
        errors="coerce"
    ),

    "month": pd.to_numeric(
        df_2026["start_month"].astype("string"),
        errors="coerce"
    ),

    "day": pd.to_numeric(
        df_2026["start_day"].astype("string"),
        errors="coerce"
    )

}, errors="coerce")

print("\nFirst Interview Start:")
print(survey_dates.min())

print("\nLast Interview Start:")
print(survey_dates.max())

print("\nMissing Interview Dates:")
print(survey_dates.isna().sum())

print("\nInterviews Per Month:")
print(
    survey_dates.dt.to_period("M")
    .value_counts()
    .sort_index()
)

# 13. Step 75 - Locate documentation

print("\nAll Downloaded World Bank Files:")

for p in sorted(folder.rglob("*")):

    if p.is_file():

        print(p.relative_to(folder))

        if (
            p.suffix.lower() == ".zip"
            and is_zipfile(p)
        ):

            with ZipFile(p) as archive:

                for member in archive.namelist():
                    print("ZIP member:", member)

# 14. Step 76 - Additional validation

print("\nAdditional Validation:")

check = merged.merge(

    pd.DataFrame({
        "idstd": df_2026["idstd"],
        "Interview_Date": survey_dates
    }),

    on="idstd",
    validate="one_to_one"
)

invalid_dates = (

    check["Adoption_Date"].dt.to_period("M")

    > check["Interview_Date"].dt.to_period("M")

).sum()

print(
    "Adoption Dates After Interview Month:",
    invalid_dates
)

latest = historical_monthly.groupby(
    "Industry"
)[col].last()

survey_rates = summary[
    "Weighted_Adoption_Percentage"
].reindex(latest.index)

invalid_rates = (
    latest - survey_rates > 0.0001
).sum()

print(
    "December 2025 Rates Above Survey Rates:",
    invalid_rates
)

# 15. Weight diagnostics

print("\nWeight Diagnostics by Industry:")

for industry, group in merged.groupby(
    "a4a", observed=True
):

    weights = group["wt"]

    effective_n = (
        weights.sum() ** 2
        / (weights ** 2).sum()
    )

    print(
        f"{industry}: "
        f"Companies={len(weights)}, "
        f"Effective Sample Size={effective_n:.2f}"
    )

print("\nValidation Process Completed.")

print(
    "Note: Historical data is reconstructed "
    "from one follow-up survey."
)

print(
    "Weight diagnostics do not replace "
    "survey-design variance estimation."
)

print(
    "Documentation verification and model "
    "stability testing are still required."
)

print("No raw survey data has been exported.")

# Step 77 - Extract survey documentation

documentation_folder = folder / "AI_Documentation"

documentation_folder.mkdir(exist_ok=True)

for p in folder.rglob("*.zip"):

    if p.is_file() and "India2026" in p.name:

        with ZipFile(p) as archive:

            for member in archive.namelist():

                if member.lower().endswith(".pdf"):

                    filename = Path(member).name

                    destination = documentation_folder / filename

                    destination.write_bytes(
                        archive.read(member)
                    )

                    print("Extracted:", filename)

print("\nDocumentation Folder:")
print(documentation_folder)

# Step 79 - Verify AI adoption classification

technology_columns = [
    "ai_b2a1",
    "ai_b2a2",
    "ai_b2a3",
    "ai_b2a4",
    "ai_b2a5",
    "ai_b2a6"
]

print("\nAI Technology Response Values:")

for column in technology_columns:
    print("\n", column)
    print(df_2026[column].value_counts(dropna=False))

print("\nRealized Industry Variable Available:")

print("d1a1a_v4" in df_2025.columns)

print("\nStep 79 Completed.")

# Step 80 - Model stability testing

stability_records = []

for cutoff in [24, 27, 30]:

    for industry, group in historical_monthly.groupby("Industry"):

        group = group.sort_values("Month_Index")

        training = group[group["Month_Index"] <= cutoff]

        testing = group[
            (group["Month_Index"] > cutoff)
            & (group["Month_Index"] <= cutoff + 6)
        ]

        y = training["Cumulative_Adoption_Percentage"]

        actual = testing["Cumulative_Adoption_Percentage"]

        # Baseline Model

        last_value = y.iloc[-1]

        baseline_pred = np.full(
            len(testing), last_value
        )

        # Bounded Growth Model

        first_value = y.iloc[-6]

        remaining_start = max(100 - first_value, 0.0001)
        remaining_end = max(100 - last_value, 0.0001)

        growth_rate = 1 - (
            remaining_end / remaining_start
        ) ** (1 / 5)

        growth_rate = np.clip(growth_rate, 0, 1)

        future = np.arange(1, len(testing) + 1)

        bounded_pred = 100 - (
            (100 - last_value)
            * (1 - growth_rate) ** future
        )

        stability_records.append({
            "Industry": industry,
            "Training_Cutoff": cutoff,
            "Baseline_MAE": mean_absolute_error(
                actual, baseline_pred
            ),
            "Bounded_MAE": mean_absolute_error(
                actual, bounded_pred
            )
        })

stability_results = pd.DataFrame(stability_records)

print("\nModel Stability Results:")

print(
    stability_results.groupby("Training_Cutoff")[
        ["Baseline_MAE", "Bounded_MAE"]
    ].mean().round(4)
)

print("\nOverall Average MAE:")

print(
    stability_results[
        ["Baseline_MAE", "Bounded_MAE"]
    ].mean().round(4)
)

# Verify AI adoption classification

calculated_adoption = (
    df_2026[technology_columns]
    .eq("Yes")
    .any(axis=1)
    .astype(int)
)

print("\nAI Adoption Classification Mismatches:")

print(
    (calculated_adoption != df_2026["ai_adopt1"]).sum()
)

print("\nStep 80 Completed.")

# Step 81 - Future AI adoption scenarios

scenario_records = []

scenarios = {
    "Slow": 0.05,
    "Moderate": 0.10,
    "Fast": 0.20
}

for industry, row in summary.iterrows():

    current_adoption = row[
        "Weighted_Adoption_Percentage"
    ]

    for scenario, growth_rate in scenarios.items():

        for year in range(2027, 2031):

            # Years from April 2026 to December
            years = year - 2026 + 8 / 12

            projected = 100 - (
                (100 - current_adoption)
                * (1 - growth_rate) ** years
            )

            scenario_records.append({
                "Industry": industry,
                "Year": year,
                "Scenario": scenario,
                "2026_Survey_Percentage": round(
                    current_adoption, 2
                ),
                "Projected_Adoption_Percentage": round(
                    projected, 2
                )
            })

future_projections = pd.DataFrame(scenario_records)

print("\nFuture AI Adoption Projections:")

print(future_projections.to_string(index=False))

print("\nProjection Dataset Shape:")
print(future_projections.shape)

print("\nModerate Scenario Summary:")

moderate = future_projections[
    future_projections["Scenario"] == "Moderate"
]

print(moderate.pivot(
    index="Industry",
    columns="Year",
    values="Projected_Adoption_Percentage"
).to_string())

print("\nStep 81 Completed.")

# Step 82 - Save results and generate graphs

import matplotlib.pyplot as plt

output_folder = Path("datasets")
output_folder.mkdir(exist_ok=True)

# Save aggregate results locally
# Only if permitted by World Bank data-use terms

future_projections.to_csv(
    output_folder / "india_industry_projections.csv",
    index=False
)

model_comparison.to_csv(
    output_folder / "india_model_comparison.csv",
    index=False
)

# Graph 1 - Industry adoption in 2030

final_year = future_projections[
    (future_projections["Year"] == 2030)
    & (future_projections["Scenario"] == "Moderate")
].sort_values("Projected_Adoption_Percentage")

plt.figure(figsize=(12, 9))

plt.barh(
    final_year["Industry"],
    final_year["Projected_Adoption_Percentage"]
)

plt.xlabel("Projected AI Adoption (%)")
plt.title("Indian Industry AI Adoption - 2030\nModerate Scenario")
plt.xlim(0, 100)
plt.tight_layout()

plt.savefig("india_adoption_2030.png", dpi=300)
plt.close()

# Graph 2 - IT industry future scenarios

it_data = future_projections[
    future_projections["Industry"] == "IT & IT Services"
]

plt.figure(figsize=(10, 6))

for scenario in ["Slow", "Moderate", "Fast"]:

    data = it_data[
        it_data["Scenario"] == scenario
    ].sort_values("Year")

    plt.plot(
        data["Year"],
        data["Projected_Adoption_Percentage"],
        marker="o",
        label=scenario
    )

plt.title("IT Industry AI Adoption Scenarios")
plt.xlabel("Year")
plt.ylabel("Projected AI Adoption (%)")
plt.xticks([2027, 2028, 2029, 2030])
plt.ylim(0, 100)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig("india_ai_scenarios.png", dpi=300)
plt.close()

print("\nCSV Files Saved Successfully.")
print("Graphs Generated Successfully.")
print("Step 82 Completed.")
