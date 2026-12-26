# AI Transformation Regression

## Project Overview

AI Transformation Regression is a machine learning project that analyzes Artificial Intelligence adoption across Indian industries using real-world survey data, regression techniques, and interactive data visualization.

The project explores possible AI adoption growth from 2027 to 2030 under different growth scenarios.

## Project Objectives

- Analyze AI adoption across Indian industries.
- Perform data cleaning and preprocessing.
- Evaluate different regression and prediction methods.
- Estimate future AI adoption under different growth assumptions.
- Develop an interactive dashboard for result visualization.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Altair

## Data Sources

| Source                                                              | Purpose                                          |
| ------------------------------------------------------------------- | ------------------------------------------------ |
| [World Bank Enterprise Surveys](https://www.enterprisesurveys.org/) | Main Indian industry AI adoption analysis        |
| [IMF](https://data.imf.org/)                                        | AI usage trends in India                         |
| [OECD](https://data-explorer.oecd.org/)                             | International business AI adoption analysis      |
| [Mendeley Data](https://data.mendeley.com/)                         | Supporting global industry AI adoption estimates |

## Dataset Summary

| Parameter                        | Details          |
| -------------------------------- | ---------------- |
| Country                          | India            |
| Survey period                    | March–April 2026 |
| Surveyed companies               | 1,355            |
| Reported AI adopters             | 520              |
| Industry sampling categories     | 18               |
| Reconstructed historical records | 648              |
| Future projection records        | 216              |
| Projection period                | 2027–2030        |

## Project Methodology

1. Dataset collection
2. Data cleaning and preprocessing
3. Dataset merging using company identification numbers
4. Survey-weighted adoption percentage calculation
5. Historical adoption reconstruction
6. Chronological training and testing split
7. Regression model development
8. Model performance evaluation
9. Future growth scenario analysis
10. Interactive dashboard development

## Models Used

### Linear Regression

Identifies straight-line relationships between time and AI adoption.

### Polynomial Regression

Identifies nonlinear growth patterns in historical data.

### Simple Baseline Model

Uses the latest available adoption percentage as the next estimated value.

### Bounded Growth Model

Estimates adoption growth while keeping percentages between zero and one hundred.

## Model Performance

| Model                 |     MAE |    RMSE |
| --------------------- | ------: | ------: |
| Simple Baseline       |  4.1515 |  5.2490 |
| Bounded Growth        |  4.3478 |  4.9359 |
| Polynomial Regression |  4.5709 |  5.3042 |
| Linear Regression     | 10.0461 | 10.5534 |

MAE represents Mean Absolute Error, while RMSE represents Root Mean Squared Error. Lower values indicate smaller prediction errors.

The Simple Baseline Model achieved the lowest MAE, while the Bounded Growth Model achieved the lowest RMSE in the original historical testing period.

## Model Stability Analysis

| Model           | Average MAE |
| --------------- | ----------: |
| Simple Baseline |      6.0909 |
| Bounded Growth  |      5.6942 |

The Bounded Growth Model achieved a lower average MAE across three overlapping historical testing periods.

These results do not establish independent long-term forecasting accuracy.

## Future Growth Scenarios

| Scenario        | Assumed Annual Adoption Rate |
| --------------- | ---------------------------: |
| Slow Growth     |                           5% |
| Moderate Growth |                          10% |
| Fast Growth     |                          20% |

These assumed rates apply to remaining non-adopters. They are scenario assumptions rather than growth rates learned directly from the regression models.

## Selected Results — Moderate Growth Scenario

| Industry           | 2026 Survey Estimate | 2030 Projection |
| ------------------ | -------------------: | --------------: |
| IT and IT Services |               79.62% |          87.54% |
| Pharmaceuticals    |               59.04% |          74.95% |
| Chemicals          |               43.24% |          65.28% |
| Motor Vehicles     |               37.97% |          62.06% |
| Retail             |                7.67% |          43.53% |
| Transport          |                2.37% |          40.29% |

The projected percentages represent possible future outcomes under the selected growth assumptions, not guaranteed predictions.

## Dashboard Features

- Historical AI usage analysis
- Regression model performance comparison
- Indian industry AI adoption analysis
- Interactive industry selection
- Growth scenario selection
- Future adoption projections
- Interactive graphs and data tables
- Global industry comparisons
- OECD company-size analysis
- CSV download options

## Installation and Execution

### Step 1 — Clone the Repository

```bash
git clone https://github.com/maddulurilokeshkumar2508-lgtm/AI-Transformation-Regression.git
```

### Step 2 — Open the Project Directory

```bash
cd AI-Transformation-Regression
```

### Step 3 — Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 4 — Prepare the Data

Obtain the required datasets from their original sources, following their respective access requirements and data-use terms.

Prepare the expected dataset files and generate the required CSV outputs and graphs using the project scripts.

### Step 5 — Run the Dashboard

```bash
python -m streamlit run dashboard.py
```

Open the following address in your browser:

[http://localhost:8501](http://localhost:8501)

## Dataset Availability and Reproducibility

Raw datasets and generated CSV files and graphs are excluded from this public repository.

World Bank survey data must be obtained through authorized access and handled according to the applicable data-use agreement.

The repository contains the project source code and documentation. Additional dataset preparation is required before the dashboard can run.

## Project Limitations

- Historical adoption records were reconstructed from a single follow-up survey.
- Future projections depend on assumed growth rates.
- Long-term prediction accuracy has not been established.
- Some industries have small effective sample sizes.
- Industry groups represent survey sampling categories.
- Results do not represent every business in India.
- IMF work-related AI message share does not represent overall AI adoption.
- OECD and Mendeley datasets are used for supporting analysis.
- Future growth scenarios assume no abandonment of AI adoption.

## Learning Outcomes

Through this project, I gained practical knowledge of:

- Real-world dataset collection
- Data cleaning and preprocessing
- Exploratory data analysis
- Regression techniques
- Model performance evaluation
- Data visualization
- Streamlit dashboard development
- Git and GitHub version control

## Project Status

- Project development: Completed
- Data preprocessing: Completed
- Model evaluation: Completed
- Dashboard development: Completed
- Local application testing: Completed
- GitHub publication: Completed
- Live dashboard deployment: Not deployed

## Conclusion

The AI Transformation Regression project provides an interactive approach to analyzing Artificial Intelligence adoption across Indian industries.

It compares multiple prediction methods and explores possible AI adoption growth from 2027 to 2030 under different scenarios.

The project demonstrates the practical application of machine learning, statistical analysis, data visualization, and interactive dashboard development.

## Acknowledgements

World Bank Enterprise Surveys, International Monetary Fund, OECD, Mendeley Data, and the open-source Python community.

## Author

Madduluri Lokesh Kumar
