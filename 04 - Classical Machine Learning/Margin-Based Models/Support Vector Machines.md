---
tags: [Method]
---

# 01. Overview

**Support vector machines (SVMs)** learn a decision boundary by balancing a wide margin against training violations. Kernels let the boundary become nonlinear without explicitly constructing transformed features.

`SVC` performs classification. `SVR` predicts continuous targets. Its epsilon-insensitive loss ignores absolute errors up to `epsilon`.

# 02. Theory

## Foundation

Use $n$ training samples with $d$ features. For binary classification, let $vb(x)_i in RR^d$ and $y_i in {-1, +1}$. A linear SVM uses weights $vb(w) in RR^d$ and intercept $b$:

$$
f(vb(x)) := vb(w)^T vb(x) + b
$$

The decision boundary is $f(vb(x)) = 0$. For nonzero $vb(w)$, the signed distance toward the correct class is $y_i f(vb(x)_i) / norm(vb(w))$.

Under the standard normalization, the margin boundaries are $f(vb(x)) = -1$ and $f(vb(x)) = +1$. Their separation is $2 / norm(vb(w))$. Minimizing the squared weight norm therefore widens this margin.

## Formula

### Hard and soft margins

A **hard-margin SVM** minimizes $1/2 norm(vb(w))^2$ subject to $y_i f(vb(x)_i) >= 1$ for every sample. It requires linearly separable data in the chosen feature space.

A **soft-margin SVM** permits violations through nonnegative slack variables $xi_i$. For $C > 0$, it minimizes:

$$
cal(L) := 1/2 norm(vb(w))^2 + C sum_(i=1)^n xi_i \
y_i f(vb(x)_i) >= 1 - xi_i, quad xi_i >= 0
$$

Equivalently, eliminate the slack variables and use hinge loss:

$$
cal(L) = 1/2 norm(vb(w))^2 + C sum_(i=1)^n max(0, 1 - y_i f(vb(x)_i))
$$

- $xi_i = 0$: the sample reaches or exceeds its correct margin boundary.
- $0 < xi_i < 1$: it is correctly classified but inside the margin.
- $xi_i > 1$: it is misclassified. At $xi_i = 1$, its score is zero.

These interpretations use the smallest feasible slack for the fitted score. Larger `C` penalizes violations more. Smaller `C` gives stronger regularization. A violation need not be a classification error.

### Kernels

A kernel computes an inner product after a feature map $phi$:

$$
k(vb(x), vb(z)) := phi(vb(x))^T phi(vb(z))
$$

The **kernel trick** evaluates this product without constructing $phi(vb(x))$. The classifier remains linear in feature space but can be nonlinear in the original features. For an infinite-dimensional map, interpret the product as the feature-space inner product.

| **Kernel** | **Formula** | **Main behavior** |
| --- | --- | --- |
| Linear | $k(vb(x), vb(z)) := vb(x)^T vb(z)$ | A linear boundary in the supplied features. |
| Polynomial | $k(vb(x), vb(z)) := (gamma vb(x)^T vb(z) + a)^r$ | Interactions up to degree $r$ when $a > 0$. |
| RBF | $k(vb(x), vb(z)) := exp(-gamma norm(vb(x) - vb(z))^2)$ | Local similarity with an infinite-dimensional feature map. |

RBF means **radial basis function**. For RBF, larger $gamma$ makes similarity decay faster, allowing more local variation. Smaller $gamma$ gives broader influence. For polynomial kernels, `degree` sets $r$, and `coef0` sets $a$. Standard valid choices use $gamma > 0$, $a >= 0$, and positive integer $r$.

A valid kernel produces a symmetric positive-semidefinite Gram matrix $vb(K) in RR^(n times n)$. Its scalar entry $vb(K)_(i,j) := k(vb(x)_i, vb(x)_j)$ compares training samples $i$ and $j$. An arbitrary similarity or raw distance is not necessarily a valid kernel. Storing the full matrix takes quadratic memory, but solvers can cache kernel entries instead.

For nonlinear SVMs, the objective and margin use weights and the induced norm in feature space, not the original input space.

### Dual and prediction

Let $vb(alpha) in RR^n$ contain the dual coefficients. Indices $i$ and $j$ select scalar coefficients for training samples. The solver maximizes:

$$
q(vb(alpha)) := sum_(i=1)^n vb(alpha)_i - 1/2 sum_(i=1)^n sum_(j=1)^n vb(alpha)_i vb(alpha)_j y_i y_j k(vb(x)_i, vb(x)_j) \
0 <= vb(alpha)_i <= C, quad sum_(i=1)^n vb(alpha)_i y_i = 0
$$

The support-vector index set is $cal(S) := {i : vb(alpha)_i > 0}$. Prediction uses:

$$
f(vb(x)) = sum_(i in cal(S)) vb(alpha)_i y_i k(vb(x)_i, vb(x)) + b
$$

Predict by the score's sign, with a fixed tie rule at zero. Support vectors can lie on the margin, inside it, or on the wrong side of the boundary. Only they contribute directly to this prediction sum.

## Procedure

For fixed preprocessing, kernel, and `C`, a binary kernel SVM follows this procedure:

1. Represent the two classes as $-1$ and $+1$ for the optimization.
2. Compute the required kernel entries between training samples.
3. Solve the constrained dual problem for $vb(alpha)$.
4. Retain samples with nonzero coefficients as support vectors.
5. Recover $b$ from a free support vector, where $0 < vb(alpha)_i < C$ and $f(vb(x)_i) = y_i$. If none exists, the solver uses valid intercept bounds.
6. For each new sample, compute kernels against support vectors and evaluate the prediction sum.

Scikit-learn handles label encoding and optimization internally. In a binary `SVC`, a positive decision score corresponds to `classes_[1]`.

# 03. Practical

## Contracts

Use numerical `X` with shape `(n_samples, n_features)` and labels `y` with shape `(n_samples,)`. Encode categorical features and handle missing values before fitting. Labels need not be $-1$ and $+1$ in scikit-learn.

With `kernel="precomputed"`, fitting takes shape `(n_train, n_train)`. Prediction takes shape `(n_new, n_train)`, with columns in the original training order.

## Workflow

1. Reserve a test split before fitting preprocessing or tuning the model.
2. Put imputation, encoding, and scaling inside the cross-validated pipeline when needed.
3. Compare a linear kernel with RBF. Tune `C` and RBF `gamma` together on training folds.
4. Refit the selected pipeline on all training data.
5. Evaluate the untouched test split once.
6. Use the fitted pipeline for new inputs without refitting its preprocessing.

## Example

```python
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

pipeline = Pipeline([
    ("scale", StandardScaler()),
    ("svc", SVC()),
])
grid = [
    {"svc__kernel": ["linear"], "svc__C": [0.1, 1, 10]},
    {
        "svc__kernel": ["rbf"],
        "svc__C": [0.1, 1, 10],
        "svc__gamma": ["scale", 0.001, 0.01, 0.1],
    },
]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
search = GridSearchCV(
    pipeline, grid, scoring="accuracy", cv=cv, refit=True, error_score="raise"
)
search.fit(X_train, y_train)

clf = search.best_estimator_
y_pred = clf.predict(X_test)
scores = clf.decision_function(X_test)
assert y_pred.shape == scores.shape == y_test.shape
print("Best parameters:", search.best_params_)
print("CV accuracy:", search.best_score_)
print("Test accuracy:", accuracy_score(y_test, y_pred))
print("Support vectors per class:", clf.named_steps["svc"].n_support_)
```

Cross-validation fits a separate scaler within each training fold. The final refit learns scaling from the full training split only. `support_vectors_` contains vectors in those scaled coordinates. For binary `SVC`, `dual_coef_` stores the signed products $vb(alpha)_i y_i$.

`decision_function` returns scores, not probabilities. `probability=True` enables extra calibration during fitting, which costs more time. Its probability-based labels can disagree with `predict`.

For multiclass tasks, `SVC` trains one-versus-one classifiers. Its default `decision_function_shape="ovr"` changes the score presentation, not that training strategy.

## Limitations

- Kernel `SVC` training becomes expensive as the sample count grows. Prediction cost also grows with the number of support vectors.
- Unscaled features can dominate distances and dot products. Inspect scaling before expanding the search.
- Large `C` and large RBF `gamma` can overfit noise. A very small `gamma` can underfit.
- For large linear problems, try `LinearSVC` or `SGDClassifier(loss="hinge")`. `LinearSVC` defaults to squared hinge loss and regularizes the intercept, so it is not identical to `SVC(kernel="linear")`.

## Parameters

### Library defaults

These defaults apply to scikit-learn `SVC`.

Compare the **Linear** and **RBF** starting grids from the example. Use `gamma` only in the RBF grid.

| **Parameter**  | **Effect**                                           | **Library default**                                                           | **User defaults**                      |
| -------------- | ---------------------------------------------------- | ----------------------------------------------------------------------------- | -------------------------------------- |
| `kernel`       | Selects the similarity and feature space.            | `"rbf"`                                                                       | Linear: `"linear"`. RBF: `"rbf"`.      |
| `C`            | Positive penalty multiplier for margin violations.   | `1.0`                                                                         | Both: `0.1`, `1`, `10`                 |
| `gamma`        | Kernel coefficient for RBF, polynomial, and sigmoid. | `"scale"` (uses feature count and variance after training-data preprocessing) | RBF: `"scale"`, `0.001`, `0.01`, `0.1` |
| `degree`       | Degree of the polynomial kernel.                     | `3`                                                                           | --                                     |
| `coef0`        | Offset in the polynomial and sigmoid kernels.        | `0.0`                                                                         | --                                     |
| `class_weight` | Multiplies `C` separately for each class.            | `None` (all classes have weight `1`)                                          | Imbalanced classes: `"balanced"`       |

### Common parameters

| **Parameter**  | **Starting point**                          | **When to change it**                                                   |
| -------------- | ------------------------------------------- | ----------------------------------------------------------------------- |
| `kernel`       | Compare `"linear"` and `"rbf"`.              | Prefer the linear kernel if RBF does not improve validation enough to justify its cost. |
| `C`            | Use the starting grid for either kernel.   | Try smaller values for stronger regularization if the model overfits.   |
| `gamma`        | Try `"scale"` for RBF after scaling inputs.  | Compare numeric values when RBF fits too locally or misses local patterns. |
| `class_weight` | Start with `None`.                          | For imbalanced classes, compare `"balanced"` using a suitable metric instead of accuracy alone. |

## Tuning

- For RBF, search `C` and numeric `gamma` together on logarithmic grids, then refine promising regions. Fit preprocessing within each fold.
- If the best value lies at a grid boundary, expand that side of the grid using validation results.
- In `SVR`, tune `epsilon` with `C` and the kernel parameters. Its meaning depends on the target scale.

# 04. References

- [scikit-learn: Support vector machines, kernels, and mathematical formulation](https://scikit-learn.org/stable/modules/svm.html)
- [scikit-learn: SVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html)
- [scikit-learn: RBF SVM parameters](https://scikit-learn.org/stable/auto_examples/svm/plot_rbf_parameters.html)
- [scikit-learn: SVR](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html)
