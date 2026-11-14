---
tags: [Method]
---

# 01. Overview

**K nearest neighbors (KNN)** predicts from nearby training samples. Classification uses their labels. Regression averages their targets.

Fitting stores the training data and can build a search index. Prediction performs the neighbor search rather than applying a learned global decision function.

# 02. Theory

## Formula

Let training samples be $vb(x)_i in RR^d$ with targets $y_i$. The method assumes that nearby samples tend to have similar targets.

Two common distances between $vb(x), vb(z) in RR^d$ are:

$$
delta_2(vb(x), vb(z)) &:= norm(vb(x) - vb(z)) \
delta_1(vb(x), vb(z)) &:= sum_(j=1)^d abs(vb(x)_j - vb(z)_j)
$$

Here, $j$ indexes scalar feature components. These are Euclidean and Manhattan distance, respectively.

For a query $vb(x)$, let $cal(N)$ contain the indices of its $k$ nearest training samples. With nonnegative weights $a_i$ and a positive total weight, the class vote fraction is:

$$
vb(p)_c &:= (sum_(i in cal(N), y_i = c) a_i) / (sum_(i in cal(N)) a_i) \
hat(y) &:= op("argmax")_c vb(p)_c
$$

`weights="uniform"` gives each neighbor equal weight. `weights="distance"` uses inverse distance. If selected neighbors include exact matches, scikit-learn gives weight only to those matches.

`KNeighborsRegressor` uses the weighted mean instead:

$$
hat(y) := (sum_(i in cal(N)) a_i y_i) / (sum_(i in cal(N)) a_i)
$$

# 03. Practical

## Example

Use numerical `X` with shape `(n_samples, n_features)` and `y` with shape `(n_samples,)`. Handle missing values and encode categories first. Feature scales determine which samples count as neighbors.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

clf = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=5, weights="distance"),
)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
probabilities = clf.predict_proba(X_test)
assert y_pred.shape == y_test.shape
assert probabilities.shape == (len(y_test), 2)
print("Accuracy:", accuracy_score(y_test, y_pred))
```

The scaler learns from the training split only. Probability columns follow `clf.classes_` and contain weighted vote fractions. They are not guaranteed to be calibrated probabilities.

## Limitations

- Irrelevant features and high dimensionality can make distances less useful.
- Storing the training data costs memory. Brute-force prediction compares every query with every stored sample.
- Equal distances at the neighbor cutoff can make predictions depend on training order. An odd `k` does not eliminate every voting tie.

## Tuning

- Tune `n_neighbors`, `weights`, and `metric` using validation data or cross-validation. Keep scaling inside the cross-validated pipeline.
- Smaller `k` gives more local, noise-sensitive predictions. Larger `k` smooths predictions but can underfit.
- Compare `metric="euclidean"` and `metric="manhattan"` after scaling. Keep `k` no larger than the smallest training fold.

# 04. References

- [scikit-learn: Nearest neighbors](https://scikit-learn.org/stable/modules/neighbors.html)
- [scikit-learn: KNeighborsClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html)
- [scikit-learn: KNeighborsRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsRegressor.html)
