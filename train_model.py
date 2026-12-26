import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import root_mean_squared_error
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("datasets/imf_regression_data.csv")
df = df.sort_values("Month_Index")

# Select input and target
X = df[["Month_Index"]]
y = df["Work_Related_Percentage"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, shuffle=False
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

print("Model trained successfully")
print("Coefficient:", model.coef_[0])
print("Intercept:", model.intercept_)

# Predict and evaluate
y_pred = model.predict(X_test)

print("MAE:", mean_absolute_error(y_test, y_pred))
print("RMSE:", root_mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Create graph
plt.figure(figsize=(10, 6))

plt.plot(X_train["Month_Index"], y_train,
         label="Training Data")

plt.plot(X_test["Month_Index"], y_test,
         marker="o", label="Actual Values")

plt.plot(X_test["Month_Index"], y_pred,
         marker="x", label="Predicted Values")

plt.xlabel("Month")
plt.ylabel("Work-related AI Percentage")
plt.title("Actual vs Predicted AI Usage")
plt.legend()
plt.grid(True)
plt.tight_layout()

# Save and display graph
plt.savefig("actual_vs_predicted.png", dpi=300)
print("Graph saved successfully")
plt.show()
import numpy as np

baseline_pred = np.full(len(y_test), y_train.iloc[-1])

print("\nBaseline Model Results:")
print("MAE:", mean_absolute_error(y_test, baseline_pred))
print("RMSE:", root_mean_squared_error(y_test, baseline_pred))
print("R2 Score:", r2_score(y_test, baseline_pred))
from sklearn.preprocessing import PolynomialFeatures

poly = PolynomialFeatures(degree=2, include_bias=False)

X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

poly_model = LinearRegression()
poly_model.fit(X_train_poly, y_train)

poly_pred = poly_model.predict(X_test_poly)

print("\nPolynomial Regression Results:")
print("MAE:", mean_absolute_error(y_test, poly_pred))
print("RMSE:", root_mean_squared_error(y_test, poly_pred))
print("R2 Score:", r2_score(y_test, poly_pred))
plt.figure(figsize=(10, 6))

plt.plot(X_test["Month_Index"], y_test,
         marker="o", label="Actual Values")

plt.plot(X_test["Month_Index"], y_pred,
         marker="x", label="Linear Regression")

plt.plot(X_test["Month_Index"], baseline_pred,
         marker="s", label="Simple Baseline")

plt.plot(X_test["Month_Index"], poly_pred,
         marker="d", label="Polynomial Regression")

plt.xlabel("Month Index")
plt.ylabel("Work-related AI Percentage")
plt.title("Regression Model Comparison")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("model_comparison.png", dpi=300)

print("Model comparison graph saved successfully")

plt.show()
from sklearn.model_selection import TimeSeriesSplit

tscv = TimeSeriesSplit(n_splits=3, test_size=3)

results = []

for fold, (train_idx, test_idx) in enumerate(tscv.split(X), 1):

    X_tr = X.iloc[train_idx]
    X_te = X.iloc[test_idx]
    y_tr = y.iloc[train_idx]
    y_te = y.iloc[test_idx]

    linear = LinearRegression()
    linear.fit(X_tr, y_tr)
    linear_predictions = linear.predict(X_te)

    baseline = np.full(len(y_te), y_tr.iloc[-1])

    p = PolynomialFeatures(degree=2, include_bias=False)
    polynomial = LinearRegression()
    polynomial.fit(p.fit_transform(X_tr), y_tr)
    polynomial_predictions = polynomial.predict(p.transform(X_te))

    results.append({
        "Fold": fold,
        "Linear MAE": mean_absolute_error(y_te, linear_predictions),
        "Baseline MAE": mean_absolute_error(y_te, baseline),
        "Polynomial MAE": mean_absolute_error(y_te, polynomial_predictions)
    })

results_df = pd.DataFrame(results)

print("\nCross-Validation Results:")
print(results_df.to_string(index=False))

print("\nAverage MAE:")
print(results_df.drop(columns="Fold").mean())
results_df.to_csv(
    "datasets/cross_validation_results.csv",
    index=False
)

average_results = results_df.drop(columns="Fold").mean()

average_results.to_csv(
    "datasets/average_model_results.csv",
    header=["Average_MAE"]
)

print("\nModel evaluation results saved successfully")
print("Best performing method:", average_results.idxmin())
print("Lowest average MAE:", average_results.min())

# ==========================================
# Ridge and Lasso Regularization Experiment
# ==========================================

from sklearn.linear_model import Ridge, Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

regularized_models = {
    "Ridge Regression": make_pipeline(
        StandardScaler(),
        Ridge(alpha=1.0)
    ),
    "Lasso Regression": make_pipeline(
        StandardScaler(),
        Lasso(alpha=0.1, max_iter=10000)
    )
}

# Preserve existing model predictions
predictions = {
    "Linear Regression": y_pred,
    "Baseline": baseline_pred,
    "Polynomial Regression": poly_pred
}

# Train Ridge and Lasso
for name, reg_model in regularized_models.items():
    reg_model.fit(X_train, y_train)
    predictions[name] = reg_model.predict(X_test)

# Compare all five methods
final_results = []

for name, pred in predictions.items():
    final_results.append({
        "Model": name,
        "MAE": mean_absolute_error(y_test, pred),
        "RMSE": root_mean_squared_error(y_test, pred),
        "R2": r2_score(y_test, pred)
    })

final_results_df = pd.DataFrame(final_results)

print("\nFinal Model Comparison:")
print(final_results_df.round(4).to_string(index=False))

final_results_df.to_csv(
    "datasets/final_regression_comparison.csv",
    index=False
)

# Time-series cross-validation
regularization_cv = []

for fold, (train_idx, test_idx) in enumerate(tscv.split(X), 1):

    X_tr = X.iloc[train_idx]
    X_te = X.iloc[test_idx]
    y_tr = y.iloc[train_idx]
    y_te = y.iloc[test_idx]

    fold_result = {
        "Fold": fold
    }

    for name, reg_model in regularized_models.items():
        reg_model.fit(X_tr, y_tr)
        pred = reg_model.predict(X_te)

        fold_result[name + " MAE"] = mean_absolute_error(
            y_te, pred
        )

    regularization_cv.append(fold_result)

regularization_cv_df = pd.DataFrame(regularization_cv)

combined_cv = results_df.merge(
    regularization_cv_df,
    on="Fold"
)

print("\nFinal Cross-Validation Results:")
print(combined_cv.round(4).to_string(index=False))

final_average = combined_cv.drop(columns="Fold").mean()

print("\nFinal Average MAE:")
print(final_average.round(4))

print("\nBest Method:", final_average.idxmin())

combined_cv.to_csv(
    "datasets/final_cross_validation.csv",
    index=False
)

# Final comparison graph
plt.figure(figsize=(10, 6))

plt.barh(
    final_results_df["Model"],
    final_results_df["MAE"],
    color="steelblue"
)

plt.xlabel("Mean Absolute Error")
plt.title("Final Regression Model Comparison")
plt.tight_layout()

plt.savefig("final_regression_comparison.png", dpi=300)
plt.close()

print("\nRegularization experiment completed successfully")
