
# AI Transformation Regression

## Developer
Lokesh Kumar

## Project Objective
Analyze AI adoption in Indian industries using
real-world datasets and regression techniques
and estimate future adoption from 2027 to 2030.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Altair

## Data Sources
- World Bank: Indian industry AI adoption data
- IMF: India AI usage data
- OECD: International business AI adoption data
- Mendeley: Global industry AI adoption estimates

## Final Dataset
- Country: India
- Survey period: March-April 2026
- Surveyed companies: 1355
- AI adopters: 520
- Industry sampling categories: 18
- Reconstructed historical records: 648
- Future projection records: 216

## Models Used
- Linear Regression
- Polynomial Regression
- Simple Baseline Model
- Bounded Growth Model

## Model Performance

| Model | MAE | RMSE |
|---|---:|---:|
| Baseline | 4.1515 | 5.2490 |
| Bounded Growth | 4.3478 | 4.9359 |
| Polynomial Regression | 4.5709 | 5.3042 |
| Linear Regression | 10.0461 | 10.5534 |

## Model Stability Results
- Baseline MAE: 6.0909
- Bounded Growth MAE: 5.6942

Bounded Growth performed better on average
across three overlapping testing periods.

## Future Growth Scenarios
- Slow: 5%
- Moderate: 10%
- Fast: 20%

These assumed annual rates apply to
remaining non-adopters.

## Final Results - Moderate Scenario

| Industry | 2026 | 2030 |
|---|---:|---:|
| IT & IT Services | 79.62% | 87.54% |
| Pharmaceuticals | 59.04% | 74.95% |
| Chemicals | 43.24% | 65.28% |
| Motor Vehicles | 37.97% | 62.06% |
| Retail | 7.67% | 43.53% |
| Transport | 2.37% | 40.29% |

## Dashboard Features
- Historical AI usage analysis
- Model performance comparison
- Indian industry adoption analysis
- Industry selection
- Growth scenario selection
- Future adoption projections
- Interactive graphs
- Global industry analysis
- OECD company-size analysis
- CSV downloads

## Limitations
- Historical adoption was reconstructed
  from one follow-up survey.
- Future projections use assumed growth rates.
- Long-term prediction accuracy is not established.
- Some industries have small effective sample sizes.
- Results do not represent every Indian business.
- Industry groups are sampling categories.
- IMF message share is not overall AI adoption.
- Global and OECD datasets are supporting data.
- World Bank data-use terms must be followed.

## Conclusion
The project analyzes AI adoption in Indian
industries, compares regression models,
and provides interactive future adoption
scenarios from 2027 to 2030.

## Project Status
Development completed.
Final application testing pending.

## Run the Project

python -m streamlit run dashboard.py
