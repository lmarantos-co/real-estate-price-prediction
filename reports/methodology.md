# Client-facing methodology

Split records into training (80%) and held-out test data (20%). Fit a simple mean baseline and a random forest on identical training samples; use cross-validation on training only. Evaluate holdout MAE, RMSE and R² and visualize prediction errors and feature importance.

## Actionable next steps
Collect verified historical transaction prices and listing dates, add geolocation and condition, test on newer periods, monitor errors by price band and neighborhood, and review for unfair disparities. No real valuations are implied by this synthetic demonstration.