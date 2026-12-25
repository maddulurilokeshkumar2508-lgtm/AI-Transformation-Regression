
import streamlit as st
import pandas as pd
import altair as alt

# Page configuration
st.set_page_config(
    page_title="AI Transformation",
    page_icon="📊",
    layout="wide"
)

# Sidebar
st.sidebar.header("AI Transformation")

st.sidebar.subheader("Project Information")
st.sidebar.write("Project Type: Machine Learning")
st.sidebar.write("Technique: Regression")
st.sidebar.write("Target Country: India")

st.sidebar.subheader("Data Sources")
st.sidebar.write("1. IMF")
st.sidebar.write("2. OECD")
st.sidebar.write("3. Mendeley")
st.sidebar.write("4. World Bank (Access Pending)")

st.sidebar.subheader("Project Status")
st.sidebar.success("Preliminary Dashboard Completed")
st.sidebar.warning("Final Indian Industry Model Pending")

st.sidebar.divider()
st.sidebar.write("Developed by Lokesh Kumar")

# Main heading
st.title("AI Transformation Regression")

st.subheader("India AI Usage Analysis")

st.write(
    "Analyzing AI usage trends using real-world datasets."
)

st.info(
    "Preliminary analysis of India's work-related AI message share. "
    "Global and OECD datasets are used for supporting analysis."
)

# Load India historical dataset
df = pd.read_csv("datasets/imf_regression_data.csv")

df = df.sort_values("Month_Index")

df["Work_Related_Percentage"] = pd.to_numeric(
    df["Work_Related_Percentage"]
)

# Display important statistics
col1, col2, col3 = st.columns(3)

col1.metric("Total Records", len(df))

col2.metric(
    "Initial Work-related Share",
    f"{df['Work_Related_Percentage'].iloc[0]:.1f}%"
)

col3.metric(
    "Latest Work-related Share",
    f"{df['Work_Related_Percentage'].iloc[-1]:.1f}%"
)

# Historical trend graph
st.subheader("India Work-related AI Message Trends")

historical_chart = alt.Chart(df).mark_line(
    color="#00BFFF",
    point=True,
    strokeWidth=3
).encode(
    x=alt.X(
        "Period:N",
        title="Month",
        sort=df["Period"].tolist(),
        axis=alt.Axis(
            labelAngle=0,
            values=df["Period"].iloc[::3].tolist()
        )
    ),
    y=alt.Y(
        "Work_Related_Percentage:Q",
        title="Work-related Share (%)",
        scale=alt.Scale(domain=[0, 100])
    ),
    tooltip=[
        alt.Tooltip("Period:N", title="Month"),
        alt.Tooltip(
            "Work_Related_Percentage:Q",
            title="Share (%)",
            format=".1f"
        )
    ]
).properties(height=350)

st.altair_chart(
    historical_chart,
    width="stretch"
)

st.subheader("Historical Dataset")

st.dataframe(df, width="stretch")

st.caption(
    "Source: IMF AI Adoption and Usage, OpenAI indicators."
)

st.divider()

# Model performance comparison
st.subheader("Model Performance Comparison")

results = pd.read_csv(
    "datasets/average_model_results.csv",
    index_col=0
)

results["Average_MAE"] = pd.to_numeric(
    results["Average_MAE"]
)

model_names = {
    "Linear MAE": "Linear Regression",
    "Baseline MAE": "Simple Baseline",
    "Polynomial MAE": "Polynomial Regression"
}

best_method = results["Average_MAE"].idxmin()

model_data = results.copy()

model_data.index = [
    model_names.get(name, name)
    for name in model_data.index
]

model_data.index.name = "Model"

model_data = model_data.reset_index()

st.dataframe(
    model_data,
    width="stretch",
    hide_index=True
)

model_chart = alt.Chart(model_data).mark_bar(
    cornerRadiusEnd=5
).encode(
    x=alt.X(
        "Model:N",
        title="Prediction Method",
        sort=alt.SortField(
            field="Average_MAE",
            order="ascending"
        ),
        axis=alt.Axis(labelAngle=0)
    ),
    y=alt.Y(
        "Average_MAE:Q",
        title="Average MAE",
        scale=alt.Scale(zero=True)
    ),
    color=alt.condition(
        alt.datum.Model == model_names.get(
            best_method, best_method
        ),
        alt.value("#2ECC71"),
        alt.value("#00BFFF")
    ),
    tooltip=[
        "Model:N",
        alt.Tooltip(
            "Average_MAE:Q",
            title="Average MAE",
            format=".4f"
        )
    ]
).properties(height=350)

model_labels = model_chart.mark_text(
    dy=-10,
    fontSize=13,
    color="#AAAAAA"
).encode(
    text=alt.Text("Average_MAE:Q", format=".4f"),
    color=alt.value("#AAAAAA")
)

st.altair_chart(
    model_chart + model_labels,
    width="stretch"
)

st.success(
    "Best performing method: "
    + model_names.get(best_method, best_method)
)

st.caption(
    "Lower average cross-validation MAE indicates "
    "better prediction performance in this experiment."
)

st.divider()

# India prediction results
st.subheader("India Work-related AI Message Predictions")

forecast = pd.read_csv(
    "datasets/india_ai_forecast.csv"
)

forecast["Predicted_Percentage"] = pd.to_numeric(
    forecast["Predicted_Percentage"]
)

st.dataframe(
    forecast,
    width="stretch",
    hide_index=True
)

forecast_chart = alt.Chart(forecast).mark_line(
    color="#00BFFF",
    point=True,
    strokeWidth=3
).encode(
    x=alt.X(
        "Period:N",
        title="Prediction Month",
        sort=forecast["Period"].tolist(),
        axis=alt.Axis(labelAngle=0)
    ),
    y=alt.Y(
        "Predicted_Percentage:Q",
        title="Predicted Share (%)",
        scale=alt.Scale(domain=[0, 100])
    ),
    tooltip=[
        "Period:N",
        alt.Tooltip(
            "Predicted_Percentage:Q",
            title="Predicted Share (%)",
            format=".1f"
        )
    ]
).properties(height=300)

forecast_labels = forecast_chart.mark_text(
    dy=-15,
    fontSize=14,
    color="#00BFFF"
).encode(
    text=alt.Text(
        "Predicted_Percentage:Q",
        format=".1f"
    )
)

st.altair_chart(
    forecast_chart + forecast_labels,
    width="stretch"
)

st.info(
    "Predictions generated using the Simple Baseline method. "
    "The method uses the last observed value for each prediction."
)

st.caption(
    "Estimated work-related message share after June 2026. "
    "These are not verified actual values or overall "
    "Indian AI adoption rates."
)

st.divider()

# Global industry analysis
st.subheader("Global Industry AI Adoption Analysis")

industry = pd.read_csv(
    "datasets/global_industry_growth.csv"
)

selected = st.selectbox(
    "Select an industry",
    industry["Industry Sector"].tolist()
)

record = industry[
    industry["Industry Sector"] == selected
].iloc[0]

a, b, c = st.columns(3)

a.metric(
    "2022 Adoption",
    f"{record['2022_Percentage']:.1f}%"
)

b.metric(
    "2025 Adoption",
    f"{record['2025_Percentage']:.1f}%"
)

c.metric(
    "Growth (percentage points)",
    f"{record['Growth_Points']:.1f}"
)

# Horizontal industry graph
industry_chart = alt.Chart(industry).mark_bar(
    cornerRadiusEnd=4
).encode(
    x=alt.X(
        "Growth_Points:Q",
        title="Growth (Percentage Points)",
        scale=alt.Scale(zero=True)
    ),
    y=alt.Y(
        "Industry Sector:N",
        title="Industry Sector",
        sort="-x",
        axis=alt.Axis(labelLimit=400)
    ),
    color=alt.condition(
        alt.datum["Industry Sector"] == selected,
        alt.value("#2ECC71"),
        alt.value("#00BFFF")
    ),
    tooltip=[
        "Industry Sector:N",
        alt.Tooltip(
            "2022_Percentage:Q",
            title="2022 Adoption (%)",
            format=".1f"
        ),
        alt.Tooltip(
            "2025_Percentage:Q",
            title="2025 Adoption (%)",
            format=".1f"
        ),
        alt.Tooltip(
            "Growth_Points:Q",
            title="Growth Points",
            format=".1f"
        )
    ]
).properties(height=550)

industry_labels = industry_chart.mark_text(
    align="right",
    dx=-6,
    fontSize=12
).encode(
    text=alt.Text("Growth_Points:Q", format=".1f"),
    color=alt.value("#102030")
)

st.altair_chart(
    industry_chart + industry_labels,
    width="stretch"
)

st.caption(
    "Green bar represents the selected industry."
)

st.caption(
    "Source: Mendeley global industry estimates. "
    "These are not India-specific adoption rates."
)

st.divider()

# OECD company-size analysis
st.subheader("OECD AI Adoption by Company Size")

companies = pd.read_csv(
    "datasets/oecd_company_size_data.csv"
)

year = st.selectbox(
    "Select Year",
    sorted(companies["Year"].unique(), reverse=True)
)

filtered = companies[
    companies["Year"] == year
].copy()

filtered["AI_Adoption_Percentage"] = pd.to_numeric(
    filtered["AI_Adoption_Percentage"]
)

# Improved OECD graph
company_chart = alt.Chart(filtered).mark_bar(
    color="#00BFFF",
    cornerRadiusEnd=5
).encode(
    x=alt.X(
        "Employment size class:N",
        title="Employment Size",
        axis=alt.Axis(labelAngle=0),
        sort=[
            "From 10 to 49",
            "From 50 to 249",
            "250 or more"
        ]
    ),
    y=alt.Y(
        "AI_Adoption_Percentage:Q",
        title="AI Adoption (%)",
        scale=alt.Scale(domain=[0, 100])
    ),
    tooltip=[
        "Employment size class:N",
        alt.Tooltip(
            "AI_Adoption_Percentage:Q",
            title="AI Adoption (%)",
            format=".2f"
        ),
        "Observation status:N"
    ]
).properties(height=350)

company_labels = company_chart.mark_text(
    dy=-12,
    fontSize=13,
    color="#AAAAAA"
).encode(
    text=alt.Text(
        "AI_Adoption_Percentage:Q",
        format=".2f"
    )
)

st.altair_chart(
    company_chart + company_labels,
    width="stretch"
)

st.dataframe(
    filtered[
        [
            "Employment size class",
            "AI_Adoption_Percentage",
            "Observation status"
        ]
    ],
    width="stretch",
    hide_index=True
)

st.caption(
    "Source: OECD. Time series breaks may affect "
    "comparisons across years. Not India-specific data."
)

st.divider()

# Download project results
st.subheader("Download Project Results")

files = {
    "India Historical Data": "imf_regression_data.csv",
    "India Predictions": "india_ai_forecast.csv",
    "Model Performance": "average_model_results.csv",
    "Global Industry Growth": "global_industry_growth.csv",
    "OECD Company Size Data": "oecd_company_size_data.csv"
}

for name, filename in files.items():
    with open("datasets/" + filename, "rb") as file:
        st.download_button(
            label="Download " + name,
            data=file.read(),
            file_name=filename,
            mime="text/csv"
        )

st.divider()

# Project footer
st.caption(
    "AI Transformation Regression | Developed by Lokesh Kumar"
)

# Step 83 - Indian Industry AI Projections

import streamlit as st
import pandas as pd

st.divider()

st.header("Indian Industry AI Adoption (2027-2030)")

projections = pd.read_csv(
    "datasets/india_industry_projections.csv"
)

st.caption(
    "Source: World Bank Enterprise Surveys, "
    "March-April 2026."
)

col1, col2, col3 = st.columns(3)

col1.metric("Industries", 18)
col2.metric("Surveyed Companies", 1355)
col3.metric("Projection Records", 216)

selected_industry = st.selectbox(
    "Select Indian Industry",
    sorted(projections["Industry"].unique()),
    key="india_industry_selection"
)

selected_scenario = st.selectbox(
    "Select Growth Scenario",
    ["Slow", "Moderate", "Fast"],
    index=1,
    key="india_scenario_selection"
)

filtered = projections[
    (projections["Industry"] == selected_industry)
    & (projections["Scenario"] == selected_scenario)
].sort_values("Year")

current = filtered["2026_Survey_Percentage"].iloc[0]

future = filtered[
    filtered["Year"] == 2030
]["Projected_Adoption_Percentage"].iloc[0]

col1, col2 = st.columns(2)

col1.metric("2026 Survey Adoption", f"{current:.2f}%")

col2.metric(
    "2030 Projected Adoption",
    f"{future:.2f}%",
    f"{future-current:.2f} percentage points"
)

st.subheader("Future AI Adoption Trend")

st.line_chart(
    filtered,
    x="Year",
    y="Projected_Adoption_Percentage"
)

st.dataframe(filtered, hide_index=True)

st.subheader("2030 Industry Comparison")

st.image("india_adoption_2030.png")

st.subheader("IT Industry Growth Scenarios")

st.image("india_ai_scenarios.png")

st.subheader("Regression Model Comparison")

comparison = pd.read_csv(
    "datasets/india_model_comparison.csv"
)

st.dataframe(comparison, hide_index=True)

st.warning(
    "Future values are scenario-based estimates, "
    "not guaranteed predictions. Annual adoption "
    "assumptions among remaining non-adopters "
    "are 5%, 10% and 20%."
)

st.caption(
    "Historical adoption was reconstructed from "
    "one follow-up survey. Long-term forecasting "
    "accuracy has not been established."
)
