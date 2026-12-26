# AI Transformation Regression

## Project Overview

AI Transformation Regression is a machine learning project that analyzes Artificial Intelligence adoption across Indian industries using real-world survey data, regression techniques, and interactive data visualization.

The project explores possible AI adoption growth from 2027 to 2030 under different growth scenarios.

## Project Objectives

- Analyze AI adoption across Indian industries.
- Perform data cleaning and preprocessing.
- Evaluate different regression and prediction methods.
- Explore Ridge and Lasso regularization techniques.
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

| Source | Purpose |
|---|---|
| [World Bank Enterprise Surveys](https://www.enterprisesurveys.org/) | Main Indian industry AI adoption analysis |
| [IMF](https://data.imf.org/) | Work-related AI message share analysis |
| [OECD](https://data-explorer.oecd.org/) | International business AI adoption analysis |
| [Mendeley Data](https://data.mendeley.com/) | Supporting global industry AI adoption estimates |

## Dataset Summary

### World Bank Dataset

| Parameter | Details |
|---|---|
| Country | India |
| Survey period | March–April 2026 |
| Surveyed companies | 1,355 |
| Reported AI adopters | 520 |
| Industry sampling categories | 18 |
| Reconstructed historical records | 648 |
| Future projection records | 216 |
| Projection period | 2027–2030 |

### IMF Dataset

| Parameter | Details |
|---|---|
| Monthly observations | 24 |
| Training records | 18 |
| Testing records | 6 |
| Training percentage | 75% |
| Testing percentage | 25% |
| Input feature | Month Index |
| Target variable | Work-related AI message percentage |

## Project Methodology

1. Dataset collection
2. Data cleaning and preprocessing
3. Dataset merging using company identification numbers
4. Survey-weighted adoption percentage calculation
5. Historical adoption reconstruction
6. Chronological training and testing split
7. Regression model development
8. Regularization experiments
9. Model performance evaluation
10. Time-series cross-validation
11. Future growth scenario analysis
12. Interactive dashboard development

## Models Used

### Linear Regression

Identifies straight-line relationships between time and the target variable.

### Polynomial Regression

Identifies nonlinear patterns in historical data.

### Simple Baseline Model

Uses the latest available percentage as the next estimated value.

### Bounded Growth Model

Estimates adoption growth while keeping percentages between zero and one hundred.

### Ridge Regression

Uses L2 regularization to control large model coefficients.

### Lasso Regression

Uses L1 regularization to reduce model coefficients and control model complexity.

## Evaluation Metrics

- **MAE:** Mean Absolute Error measures the average absolute prediction error.
- **RMSE:** Root Mean Squared Error measures prediction error while giving greater importance to large errors.
- **R²:** Coefficient of Determination measures predictive performance relative to a mean-based reference.

Lower MAE and RMSE values indicate smaller prediction errors. Negative R² values indicate performance worse than predicting the test-set mean.

## World Bank Industry Model Performance

| Model | MAE | RMSE |
|---|---:|---:|
| Simple Baseline | 4.1515 | 5.2490 |
| Bounded Growth | 4.3478 | 4.9359 |
| Polynomial Regression | 4.5709 | 5.3042 |
| Linear Regression | 10.0461 | 10.5534 |

The Simple Baseline Model achieved the lowest MAE, while the Bounded Growth Model achieved the lowest RMSE in the original historical testing period.

## Model Stability Analysis

| Model | Average MAE |
|---|---:|
| Simple Baseline | 6.0909 |
| Bounded Growth | 5.6942 |

The Bounded Growth Model achieved a lower average MAE across three overlapping historical testing periods.

These results do not establish independent long-term forecasting accuracy.

## IMF Regression and Regularization Analysis

A separate regression experiment was conducted using 24 monthly observations of work-related AI message percentages.

Five prediction methods were evaluated using a chronological training and testing split.

### Final Model Comparison

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 6.7628 | 7.0561 | -64.8967 |
| Baseline | 1.1667 | 1.4283 | -1.7000 |
| Polynomial Regression | 0.8959 | 0.9844 | -0.2825 |
| Ridge Regression | 5.7975 | 6.0952 | -48.1705 |
| Lasso Regression | 6.5315 | 6.8255 | -60.6596 |

Polynomial Regression achieved the lowest MAE and RMSE on the final testing dataset.

### Regularization Techniques

- Ridge Regression uses L2 regularization with alpha = 1.0.
- Lasso Regression uses L1 regularization with alpha = 0.1.
- StandardScaler was applied before regularized model training.
- Regularization parameters were experimental rather than optimized.

Ridge and Lasso improved upon Linear Regression but did not outperform the Baseline Model.

### Time-Series Cross-Validation

Three chronological validation folds were used to compare model performance.

| Fold | Linear MAE | Baseline MAE | Polynomial MAE | Ridge MAE | Lasso MAE |
|---|---:|---:|---:|---:|---:|
| 1 | 4.6999 | 0.9667 | 3.7617 | 3.7153 | 4.4916 |
| 2 | 5.0035 | 0.6667 | 0.8534 | 4.1589 | 4.8012 |
| 3 | 5.6760 | 0.7000 | 0.6054 | 4.9392 | 5.4778 |

### Average Cross-Validation Results

| Model | Average MAE |
|---|---:|
| Baseline | 0.7778 |
| Polynomial Regression | 1.7402 |
| Ridge Regression | 4.2711 |
| Lasso Regression | 4.9235 |
| Linear Regression | 5.1265 |

The Baseline Model achieved the lowest average cross-validation error.

All models produced negative R² values on the final testing dataset, indicating limited predictive performance. The small dataset limits reliable long-term forecasting.

The cross-validation periods overlap with the final testing period, so these evaluations are not fully independent.

This experiment is separate from the World Bank industry adoption analysis.

The implementation is available in `train_model.py`. Additional evaluation results and comparison graphs are generated locally.

## Future Growth Scenarios

| Scenario | Assumed Annual Adoption Rate |
|---|---:|
| Slow Growth | 5% |
| Moderate Growth | 10% |
| Fast Growth | 20% |

These assumed rates apply to remaining non-adopters. They are scenario assumptions rather than growth rates learned directly from the regression models.

## Selected Results — Moderate Growth Scenario

| Industry | 2026 Survey Estimate | 2030 Projection |
|---|---:|---:|
| IT and IT Services | 79.62% | 87.54% |
| Pharmaceuticals | 59.04% | 74.95% |
| Chemicals | 43.24% | 65.28% |
| Motor Vehicles | 37.97% | 62.06% |
| Retail | 7.67% | 43.53% |
| Transport | 2.37% | 40.29% |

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

The additional Ridge and Lasso experiment generates separate local evaluation files and graphs.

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

### Step 5 — Execute Regression Models

After preparing the required IMF dataset, run:

```bash
python train_model.py
```

This script trains and evaluates Linear Regression, Polynomial Regression, Baseline, Ridge Regression, and Lasso Regression.

### Step 6 — Run the Dashboard

After generating all required dashboard data files, run:

```bash
python -m streamlit run dashboard.py
```

Open the following address in your browser:

[http://localhost:8501](http://localhost:8501)

## Dataset Availability and Reproducibility

Raw datasets and generated CSV files and graphs are excluded from this public repository.

World Bank survey data must be obtained through authorized access and handled according to the applicable data-use agreement.

The repository contains the project source code and documentation. Additional dataset preparation is required before the dashboard and regression scripts can run.

## Project Limitations

- Historical adoption records were reconstructed from a single follow-up survey.
- Future projections depend on assumed growth rates.
- Long-term prediction accuracy has not been established.
- Some industries have small effective sample sizes.
- Industry groups represent survey sampling categories.
- Results do not represent every business in India.
- IMF work-related AI message share does not represent overall AI adoption.
- The IMF dataset contains only 24 monthly observations.
- Negative R² values indicate limited predictive performance.
- Regularization parameters were not optimized.
- Cross-validation and final testing periods are not fully independent.
- OECD and Mendeley datasets are used for supporting analysis.
- Future growth scenarios assume no abandonment of AI adoption.

## Learning Outcomes

Through this project, I gained practical knowledge of:

- Real-world dataset collection
- Data cleaning and preprocessing
- Exploratory data analysis
- Linear and Polynomial Regression
- Ridge and Lasso regularization
- Feature scaling
- Model performance evaluation
- Time-series cross-validation
- Future growth scenario analysis
- Data visualization
- Streamlit dashboard development
- Git and GitHub version control

## Project Status

- Project development: Completed
- Data preprocessing: Completed
- Regression model development: Completed
- Regularization experiments: Completed
- Model evaluation: Completed
- Time-series cross-validation: Completed
- Dashboard development: Completed
- Local application testing: Completed
- GitHub publication: Completed
- Live dashboard deployment: Not deployed

## Conclusion

The AI Transformation Regression project provides an interactive approach to analyzing Artificial Intelligence adoption across Indian industries.

The project compares multiple prediction methods, evaluates regularization techniques, and explores possible AI adoption growth from 2027 to 2030 under different scenarios.

The results demonstrate the importance of comparing regression models against simple baseline methods and understanding model limitations before making future predictions.

The project demonstrates the practical application of machine learning, statistical analysis, data visualization, and interactive dashboard development.

## Acknowledgements

World Bank Enterprise Surveys, International Monetary Fund, OECD, Mendeley Data, and the open-source Python community.

## Author

Madduluri Lokesh Kumar