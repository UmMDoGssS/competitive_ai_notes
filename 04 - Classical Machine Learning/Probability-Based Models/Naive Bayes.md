---
tags: [Method]
---

# 01. Overview

**Naive Bayes** classifies samples using class priors and feature likelihoods. It is a fast baseline, especially for text classification and high-dimensional inputs.

# 02. Theory

## Formula

Let $vb(x) in RR^d$ be a feature vector, $c$ a class label, and $vb(x)_j$ scalar feature $j$. For continuous features, $p$ denotes feature densities and $P$ denotes class probabilities. Bayes' rule gives:

$$
P(y = c | vb(x)) = (P(y = c) p(vb(x) | y = c)) / p(vb(x))
$$

The naive assumption is joint feature independence **conditional on the class**:

$$
p(vb(x) | y = c) = product_(j=1)^d p(vb(x)_j | y = c)
$$

This does not require unconditional independence. Compute log scores to avoid multiplying many small likelihoods:

$$
s_c(vb(x)) := log(P(y = c)) + sum_(j=1)^d log(p(vb(x)_j | y = c)) \
hat(y) := op("argmax")_c s_c(vb(x))
$$

The denominator is shared across classes and does not affect this choice. The estimator determines the feature likelihood model.
For discrete features, use $P$ instead of $p$ for feature likelihoods and the evidence in these formulas.

# 03. Practical

## Contracts

Choose the estimator to match the feature representation:

| Estimator | Suitable inputs |
| --- | --- |
| `GaussianNB` | Continuous values, modeled as normal within each class and feature. |
| `MultinomialNB` | Nonnegative counts, often from text. TF-IDF can also work. |
| `BernoulliNB` | Binary presence or absence indicators. |
| `CategoricalNB` | Nonnegative integer category codes, separately for each feature. |
| `ComplementNB` | Nonnegative counts or TF-IDF, often useful for imbalanced text. |

TF-IDF means **term frequency–inverse document frequency**. Do not center count features before `MultinomialNB` or `ComplementNB`, because centering can create negative values.

`GaussianNB` estimates class priors from frequencies and fits a mean and variance for each feature-class pair. Discrete variants use `alpha` for additive smoothing. This can prevent unseen events from receiving zero probability. `GaussianNB` instead adds a small variance term with `var_smoothing`.

## Example

Use `X` with shape `(n_samples, n_features)` and labels `y` with shape `(n_samples,)`. Handle missing values before fitting. This example uses continuous numerical features.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

clf = GaussianNB(var_smoothing=1e-9)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
probabilities = clf.predict_proba(X_test)
assert y_pred.shape == y_test.shape
assert probabilities.shape == (len(y_test), 2)
print("Accuracy:", accuracy_score(y_test, y_pred))
```

Probability columns follow `clf.classes_`, and each row sums to one.

## Limitations

- Correlated features can count the same evidence repeatedly and produce overconfident predictions.
- A poor likelihood model can hurt accuracy, even when the independence approximation is acceptable.
- `predict_proba` can be poorly calibrated. Evaluate calibration if probability quality matters, not only classification accuracy.

## Tuning

- Select the likelihood model from the input representation before tuning its smoothing.
- Tune `var_smoothing` for `GaussianNB`, or `alpha` for discrete variants, using validation data or cross-validation.
- For text, fit vocabulary and TF-IDF transformations within each training fold to prevent leakage.

# 04. References

- [scikit-learn: Naive Bayes and its variants](https://scikit-learn.org/stable/modules/naive_bayes.html)
- [scikit-learn: GaussianNB](https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.GaussianNB.html)
- [scikit-learn: MultinomialNB](https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.MultinomialNB.html)
