---
tags: [Method]
---

# 01. Overview

- **Linear regression** predicts a continuous target with a weighted sum of features plus an intercept.
- **Logistic regression** predicts class probabilities from a linear score. Despite its name, it is a classifier.

Both provide simple, interpretable baselines.

# 02. Theory

## Formula

Use $n$ training samples with $d$ features. Sample $i$ has feature vector $vb(x)_i in RR^d$ and target $y_i$. The weight vector is $vb(w) in RR^d$, and $b$ is the intercept. Define the linear score:

$$
z_i := vb(w)^T vb(x)_i + b
$$

### Linear regression

$$
hat(y)_i := z_i \
cal(L)_"linear" := 1/n sum_(i=1)^n (hat(y)_i - y_i)^2
$$

Ordinary least squares learns $vb(w)$ and $b$ by minimizing this mean squared error. `LinearRegression` does not regularize its coefficients.

### Logistic regression

For binary targets $y_i in {0, 1}$:

$$
vb(p)_i := sigma(z_i) = 1 / (1 + exp(-z_i)) \
cal(L)_"logistic" := -1/n sum_(i=1)^n [y_i log(vb(p)_i) + (1 - y_i) log(1 - vb(p)_i)]
$$

Where $sigma$ is the [[Sigmoid & Softmax|sigmoid]] function.
Here, $vb(p)_i$ models the probability of class 1. Training minimizes binary cross-entropy. Thresholding at 0.5 produces a linear decision boundary.
Scikit-learn adds L2 regularization by default. With the default solver, multiclass problems use softmax instead of binary sigmoid.

# 03. Practical

## Example

Use numerical features: `X` has shape `(n_samples, n_features)`, and `y` has shape `(n_samples,)`. Impute missing values and encode categorical features before fitting.

### Linear regression

```python
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

X, y = make_regression(
    n_samples=200, n_features=5, noise=10, random_state=42
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

reg = LinearRegression().fit(X_train, y_train)
y_pred = reg.predict(X_test)
assert y_pred.shape == y_test.shape
print("MSE:", mean_squared_error(y_test, y_pred))
```

### Logistic regression

```python
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

clf = make_pipeline(
    StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)
)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
probabilities = clf.predict_proba(X_test)
assert probabilities.shape == (len(y_test), 2)
print("Log loss:", log_loss(y_test, probabilities))
```

The pipeline fits the scaler only on training data, which prevents scaling leakage. `predict` returns labels. Probability columns follow `clf.classes_`, and each row sums to 1.

## Limitations

- Both use linear scores in the supplied features. Add feature transformations or try a nonlinear model when validation shows underfitting.
- Squared error makes linear regression sensitive to large residuals. Inspect outliers.
- Correlated features can destabilize coefficients. Do not interpret individual weights as causal effects.

## Tuning

- For logistic regression, smaller `C` means stronger regularization. Tune it on validation data, not the test split.
- If convergence warnings occur, check feature scaling first. Increase `max_iter` if needed.

# 04. References

- [scikit-learn: LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html)
- [scikit-learn: LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
