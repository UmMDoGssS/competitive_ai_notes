---
tags: [Method]
---

# 01. Overview

A **decision tree** routes samples through feature-threshold tests. Each leaf stores a prediction. Scikit-learn uses classification and regression trees (CART), with greedy binary splits.

# 02. Theory

## Formula

At a node, let $cal(D)$ contain $n$ samples, each with feature vector $vb(x) in RR^d$. A split sends samples with $vb(x)_j <= t$ left and the rest right. Here, $j$ indexes a scalar feature component, and $t$ is a threshold.

For class $c$, $vb(p)_c$ is the fraction of samples in the node belonging to that class. Common classification impurities are Gini impurity and [[Entropy & KL Divergence|entropy]]:

$$
"Gini"(cal(D)) &:= 1 - sum_c vb(p)_c^2 \
H(vb(p)) &:= -sum_c vb(p)_c log(vb(p)_c)
$$

For entropy, define a zero-probability term as zero. Let the child datasets be $cal(D)_"left"$ and $cal(D)_"right"$, with counts $n_"left"$ and $n_"right"$. The local Gini reduction is:

$$
delta := "Gini"(cal(D)) - n_"left"/n "Gini"(cal(D)_"left") - n_"right"/n "Gini"(cal(D)_"right")
$$

At each node, the tree selects the largest reduction among considered valid splits. It repeats this process until stopping constraints apply or no valid split remains. This greedy choice does not guarantee the globally best tree. Entropy can replace Gini impurity.

For classification, a leaf predicts its majority class. `predict_proba` returns the class fractions in that leaf. With `criterion="squared_error"`, `DecisionTreeRegressor` instead predicts the leaf's mean target. These descriptions assume unweighted samples.

# 03. Practical

## Example

Use numerical `X` with shape `(n_samples, n_features)` and targets `y` with shape `(n_samples,)`. Scaling is usually unnecessary. Encode categorical features and check missing-value support for the chosen configuration.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

clf = DecisionTreeClassifier(
    max_depth=4, min_samples_leaf=5, random_state=42
)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
probabilities = clf.predict_proba(X_test)
assert y_pred.shape == y_test.shape
assert probabilities.shape == (len(y_test), 2)
print("Accuracy:", accuracy_score(y_test, y_pred))
```

Probability columns follow `clf.classes_` and sum to one per sample. Small leaves can give extreme, poorly calibrated probabilities.

## Limitations

- Unrestricted trees can memorize training data. Small data changes can produce very different splits.
- Axis-aligned splits can need many nodes to approximate an oblique boundary.
- Squared-error regression predictions are piecewise constant and stay within the training target range, so they cannot extrapolate trends.

## Tuning

- Limit `max_depth` or increase `min_samples_leaf` to reduce complexity. Excessive restrictions can underfit.
- Larger `ccp_alpha` applies stronger cost-complexity pruning after tree growth. Its default, `0.0`, applies no such pruning.
- Tune these settings on validation data or cross-validation, not the test split. For imbalanced classification, consider `class_weight="balanced"` and a suitable metric.

# 04. References

- [scikit-learn: Decision trees](https://scikit-learn.org/stable/modules/tree.html)
- [scikit-learn: DecisionTreeClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html)
- [scikit-learn: DecisionTreeRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeRegressor.html)
