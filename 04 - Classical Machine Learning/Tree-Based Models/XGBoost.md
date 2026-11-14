---
tags: [Method]
---

# 01. Overview

**XGBoost** trains gradient-boosted [[Decision Tree|decision trees]] for classification or regression. Unlike [[Random Forest]], it adds trees **sequentially** to improve the current model. The `gbtree` booster uses loss derivatives, regularization, and efficient split search. It is a strong baseline for tabular data.

# 02. Theory

## Formula

Let $cal(D) := ((vb(x)_i, y_i))_(i=1)^n$, where $i$ indexes samples and $vb(x)_i in RR^d$ is a whole feature vector. Consider regression or binary classification with one scalar raw score, called a **margin**, per sample.

At round $t$, let $z_i^((t-1))$ be the current margin. A candidate tree $f_t$ has $r$ leaves and a leaf-weight vector $vb(w) in RR^r$. The function $q$ maps an input to its leaf index $j$, so $f_t(vb(x)) := vb(w)_(q(vb(x)))$.

Let $cal(L)(y, z)$ be a twice-differentiable sample loss. With `reg_alpha=0`, fit an **unshrunk** tree by approximately minimizing this stage objective:

$$
cal(L)_t := sum_(i=1)^n cal(L)(y_i, z_i^((t-1)) + f_t(vb(x)_i)) + gamma r + lambda/2 sum_(j=1)^r vb(w)_j^2
$$

Here, $gamma >= 0$ penalizes the number of leaves, and $lambda >= 0$ applies L2 regularization to leaf weights.

XGBoost uses a second-order approximation of the loss. Let $g_i$ and $h_i$ be its first and second derivatives with respect to the margin, evaluated at $z_i^((t-1))$. Thus, trees fit **loss derivatives**, not always ordinary target residuals.

Let $cal(I)_j$ contain the sample indices assigned to leaf $j$. For unconstrained leaf weights and positive denominators, the approximation gives:

$$
a_j &:= sum_(i in cal(I)_j) g_i \
b_j &:= sum_(i in cal(I)_j) h_i \
vb(w)_j^* &:= -a_j/(b_j + lambda)
$$

Use the same sums for prospective left and right children. The **net split gain** for splitting leaf $j$ is:

$$
delta := 1/2 (a_"left"^2/(b_"left" + lambda) + a_"right"^2/(b_"right" + lambda) - a_j^2/(b_j + lambda)) - gamma
$$

A split needs positive net gain and must satisfy the tree constraints. After fitting the tree, apply learning-rate shrinkage with $eta in (0, 1]$:

$$
z_i^((t)) <- z_i^((t-1)) + eta f_t(vb(x)_i)
$$

For squared-error regression, the final margin is the prediction. For binary logistic loss, convert the final margin $z$ to a positive-class probability with [[Sigmoid & Softmax|sigmoid]]:

$$
vb(p) := sigma(z)
$$

Multiclass models use one margin per class and usually multiple trees per round. Therefore, `n_estimators` counts boosting rounds, not always individual trees.

## Procedure

1. Initialize the margins from the objective's base score.
2. Compute loss gradients and second derivatives at the current margins.
3. Build a tree using regularized split gains. With `tree_method="hist"`, search over feature bins rather than every distinct value.
4. Add the tree's outputs, multiplied by the learning rate, to the margins.
5. Repeat until the round limit or validation-based early stopping applies.

# 03. Practical

## Contracts

- Use `X` with shape `(n_samples, n_features)` and `y` with shape `(n_samples,)`. The classifier expects integer labels from `0` to `n_classes - 1`.
- Scaling is usually unnecessary. Tree boosters learn directions for missing values. Dense zeros are valid values, while absent sparse entries are treated as missing.
- Encode categories, or use categorical DataFrame columns with `enable_categorical=True` and `tree_method="hist"`. Save native categorical models as JSON or UBJSON.
- Classifier `predict_proba` returns `(n_samples, n_classes)`, with columns ordered by `classes_`. `predict` returns labels, not margins. Use `XGBRegressor` with `objective="reg:squarederror"` for ordinary regression.

## Example

This example uses the same stratified 60/20/20 split as [[Random Forest]]. Only validation data control early stopping. The test split remains separate.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

X, y = load_breast_cancer(return_X_y=True)
X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=42
)

clf = XGBClassifier(
    objective="binary:logistic",
    tree_method="hist",
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=3,
    eval_metric="logloss",
    early_stopping_rounds=30,
    n_jobs=2,
    random_state=42,
)
clf.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

y_pred = clf.predict(X_test)
probabilities = clf.predict_proba(X_test)
assert y_pred.shape == y_test.shape
assert probabilities.shape == (len(y_test), 2)
assert np.isfinite(probabilities).all()
assert ((probabilities >= 0) & (probabilities <= 1)).all()
assert np.allclose(probabilities.sum(axis=1), 1)
print("Best boosting rounds:", clf.best_iteration + 1)
print("Test log loss:", log_loss(y_test, probabilities))
```

Set `early_stopping_rounds` in the estimator constructor. It stops after that many consecutive rounds without validation improvement. The scikit-learn wrapper automatically uses `best_iteration` for prediction. The stored booster can contain later rounds, so its full size can exceed the selected round count.

## Limitations

- Deep trees and too many rounds can overfit. A lower learning rate usually needs more rounds, not less validation.
- Large datasets, many bins, and deep trees can use substantial memory. Histogram training reduces split-search cost but does not remove this risk.
- Tree predictions are piecewise constant and do not reliably extrapolate trends. Unlike squared-error random forests, boosted predictions need not stay within the training target range.

## Parameters

These are effective defaults for XGBoost 3.4's `gbtree` booster and scikit-learn wrapper. Many wrapper arguments default to `None` and delegate to the booster.

| **Parameter**             | **Effect**                                                                                | **Default**                   |
| ------------------------- | ----------------------------------------------------------------------------------------- | ----------------------------- |
| `n_estimators`            | Maximum boosting rounds. Positive integer.                                                | `100`                         |
| `learning_rate`           | Contribution of each new tree. Range `[0, 1]`.                                            | `0.3`                         |
| `max_depth`               | Maximum depth. `0` means no limit with histogram training.                                | `6`                           |
| `min_child_weight`        | Minimum **sum of second derivatives** in a child, not generally a row count. Nonnegative. | `1`                           |
| `gamma`                   | Minimum unpenalized split gain. Nonnegative.                                              | `0`                           |
| `reg_lambda`, `reg_alpha` | L2 and L1 penalties on leaf weights. Nonnegative.                                         | `1`, `0`                      |
| `subsample`               | Fraction of training rows sampled per round. Range `(0, 1]`.                              | `1`                           |
| `colsample_bytree`        | Fraction of features sampled per tree. Range `(0, 1]`.                                    | `1`                           |
| `tree_method`             | Split-search algorithm.                                                                   | `"auto"` (currently `"hist"`) |
| `early_stopping_rounds`   | Validation patience. Requires `eval_set`.                                                 | `None` (disabled)             |

## Tuning

- Start with shallow trees, a small learning rate, and a generous round limit. Use early stopping on the metric that matches the task.
- Tune `max_depth` and `min_child_weight` to control tree complexity. Then test row sampling, feature sampling, and stronger regularization if overfitting persists.
- For imbalanced binary classes, consider `scale_pos_weight`. Validate its effect on the target metric and probability calibration.
- Use group-aware or time-aware validation when required. Keep the final test split outside `eval_set` and all tuning decisions.
- Limit `n_jobs` when cross-validation also runs in parallel. Avoid allocating all threads to every concurrent fit.

# 04. References

- [XGBoost: Introduction to boosted trees](https://xgboost.readthedocs.io/en/stable/tutorials/model.html)
- [XGBoost: Parameters](https://xgboost.readthedocs.io/en/stable/parameter.html)
- [XGBoost: Scikit-learn estimator interface](https://xgboost.readthedocs.io/en/stable/python/sklearn_estimator.html)
- [XGBoost: Categorical data](https://xgboost.readthedocs.io/en/stable/tutorials/categorical.html)
