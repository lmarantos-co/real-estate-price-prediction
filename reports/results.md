# Real Estate — Results

**Synthetic dataset:** 900 properties. Not real transactions.

- Holdout: 180 records (20%; random state 42).
- Mean-only baseline MAE: €151,772.
- Random forest holdout MAE: €34,369.
- Random forest holdout RMSE: €42,725.
- Holdout R²: 0.942.
- 3-fold training cross-validation MAE: €34,584.

## Recommendation
Use the baseline comparison to decide whether modeling adds value; for an actual client pilot, validate against verified transactions and later time periods and monitor errors by geography and price band.

## Limitation
Synthetic performance is **not** an estimate of real-world valuation performance. Predictive feature importance does not imply causation.
