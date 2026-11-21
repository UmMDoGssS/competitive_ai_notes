---
tags: [Method]
---

# 01. Overview

A **random forest** combines many [[Decision Tree|decision trees]] for classification or regression. It uses bagging and random feature selection to reduce variance. It is a useful tabular-data baseline that usually needs no feature scaling.

# 02. Theory

## Procedure

**Bagging** means **bootstrap aggregating**:

1. Draw a bootstrap dataset for each tree by sampling training rows **with replacement**. By default, each dataset has as many rows as the training set. Some rows repeat, and others are absent.
2. Fit a separate tree to each bootstrap dataset. Trees do not correct earlier trees, so training can run in parallel.
3. Aggregate the tree predictions. Averaging reduces variance, but correlation between trees limits the reduction.

A random forest adds **random feature selection at each split**. The tree searches for the best valid split while considering a random subset of features. This reduces correlation between trees compared with bagging trees that consider all features.

An **out-of-bag (OOB)** prediction uses only trees whose bootstrap datasets excluded that training row. For large training sets and full-size bootstrap samples, about 36.8% of rows are absent from each tree's dataset on average. OOB scores provide an internal validation estimate, not a replacement for a final test set. Ordinary OOB evaluation does not enforce group or time separation.

## Formula

Let $m$ be the number of trees, indexed by $b$. For a feature vector $vb(x) in RR^d$, let $f_b(vb(x))$ be tree $b$'s scalar regression prediction. The forest averages these predictions:

$$
hat(y) := 1/m sum_(b=1)^m f_b(vb(x))
$$

For classification at the same input, let $vb(p)_(b,c)$ be tree $b$'s probability for class $c$. For unweighted data, this is the class fraction in the reached leaf. Scikit-learn averages these probabilities:

$$
hat(vb(p))_c &:= 1/m sum_(b=1)^m vb(p)_(b,c) \
hat(y) &:= op("argmax")_c hat(vb(p))_c
$$

This is **not necessarily a majority vote** over the trees' predicted classes.

# 03. Practical

## Contracts

- Use numerical `X` with shape `(n_samples, n_features)` and targets `y` with shape `(n_samples,)`. Encode categorical features.
- Scaling is usually unnecessary. Current scikit-learn forests support `NaN` for supported criteria and configurations. Check support before omitting imputation.
- `predict` returns one label or regression value per sample. Classifier `predict_proba` returns `(n_samples, n_classes)`, with columns ordered by `classes_`.

## Example

This example uses the same stratified 60/20/20 train/validation/test split as [[XGBoost]]. Use validation loss for model selection. Evaluate the test split only after fixing the settings.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split

X, y = load_breast_cancer(return_X_y=True)
X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=42
)

clf = RandomForestClassifier(
    n_estimators=300,
    min_samples_leaf=2,
    oob_score=True,
    n_jobs=2,
    random_state=42,
)
clf.fit(X_train, y_train)
print("OOB accuracy:", clf.oob_score_)
print("Validation log loss:", log_loss(y_val, clf.predict_proba(X_val)))

y_pred = clf.predict(X_test)
probabilities = clf.predict_proba(X_test)
assert y_pred.shape == y_test.shape
assert probabilities.shape == (len(y_test), 2)
assert np.isfinite(probabilities).all()
assert ((probabilities >= 0) & (probabilities <= 1)).all()
assert np.allclose(probabilities.sum(axis=1), 1)
print("Test log loss:", log_loss(y_test, probabilities))
```

The default OOB score is accuracy for classification and the coefficient of determination for regression. It is not the log loss printed for validation and test data. OOB estimates require `bootstrap=True`. Too few trees can leave some rows without OOB predictions.

## Limitations

- Large forests can use substantial memory and prediction time. More trees stabilize predictions but do not remove bias from unsuitable features or tree constraints.
- Averaged leaf probabilities are not necessarily calibrated. Check calibration when probability quality matters.
- Impurity-based feature importance favors high-cardinality features. Prefer held-out permutation importance, but interpret correlated features cautiously.
- With squared-error regression, predictions stay within the training target range. The model cannot extrapolate trends beyond that range.

## Parameters

### Library defaults

These defaults apply to scikit-learn 1.9 `RandomForestClassifier` and `RandomForestRegressor` for single-output tasks.

Start with the **Baseline** settings together. Add out-of-bag (OOB) scoring if you want that diagnostic. Keep bootstrapping enabled for OOB scoring.

| **Parameter**      | **Effect**                                                                      | **Library default**                                   | **User defaults**                  |
| ------------------ | ------------------------------------------------------------------------------- | ----------------------------------------------------- | ---------------------------------- |
| `n_estimators`     | Number of trees. Positive integer.                                              | `100`                                                 | Baseline: `300`                    |
| `max_features`     | Features considered per split. More features can increase tree correlation.     | Classifier: `"sqrt"`. Regressor: `1.0` (all features). | --                                 |
| `max_depth`        | Maximum tree depth.                                                             | `None` (no depth limit)                               | --                                 |
| `min_samples_leaf` | Minimum leaf size. Positive integer or fraction in `(0, 1)`.                     | `1`                                                   | Baseline: `2`                      |
| `bootstrap`        | Samples rows with replacement for each tree.                                    | `True`                                                | --                                 |
| `max_samples`      | Number or fraction of rows drawn per tree when bootstrapping.                     | `None` (full training set size)                       | --                                 |
| `oob_score`        | Scores predictions from trees that excluded each row. Requires bootstrapping.   | `False`                                               | OOB diagnostic: `True`             |
| `criterion`        | Split objective.                                                                | Classifier: `"gini"`. Regressor: `"squared_error"`.    | --                                 |
| `class_weight`     | Classifier-only class weighting.                                                | `None` (no class weighting)                          | Imbalanced classes: `"balanced"`   |
| `n_jobs`           | Number of parallel workers. `-1` uses all processors.                            | `None` (one, unless a parallel backend overrides it)  | --                                 |

### Common parameters

| **Parameter**      | **Starting point**                       | **When to change it**                                                     |
| ------------------ | ---------------------------------------- | ------------------------------------------------------------------------- |
| `n_estimators`     | Baseline                                | Increase if the validation metric still improves within the runtime budget. |
| `min_samples_leaf` | Baseline                                | Increase if small leaves overfit. Decrease if the model underfits.          |
| `class_weight`     | No class weighting                      | For imbalanced classes, compare the weighted preset using a suitable metric. |

## Tuning

- Compare the validation metric and runtime as you add trees. Stop when the metric stabilizes or the model reaches the runtime budget.
- With the number of trees fixed, tune `max_features`, `min_samples_leaf`, and `max_depth`. Smaller leaves and deeper trees fit finer patterns but can overfit.
- Class weights can change probability calibration. Check calibration if the task uses predicted probabilities.
- Use group-aware or time-aware validation when rows are dependent. Do not tune on the final test split.

# 04. References

- [scikit-learn: Forests of randomized trees](https://scikit-learn.org/stable/modules/ensemble.html#forest)
- [scikit-learn: RandomForestClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html)
- [scikit-learn: RandomForestRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html)
