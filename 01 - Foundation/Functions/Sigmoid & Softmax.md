---
tags: [Theory]
---

# 01. Overview
The logistic sigmoid maps one real value to a probability. Softmax maps a vector of real values to probabilities that sum to one.

# 02. Theory

## Definition

### Sigmoid
For a finite real input $z$:
$$
sigma(z) := frac(1, 1 + exp(-z))
$$
Its output lies in $(0, 1)$, with $sigma(0) = 1/2$.

### Softmax
Let $vb(z) in RR^k$ be a column vector of finite logits, or unnormalized scores, for $k >= 2$ classes. For $i = 1, dots, k$:
$$
p_i := "Softmax"(vb(z))_i = frac(exp(z_i), sum_(j=1)^k exp(z_j))
$$
Each $p_i$ lies in $(0, 1)$, and $sum_(i=1)^k p_i = 1$. Normalize over classes for one example, not across examples.

## Explanation
- **Sigmoid:** Use one output for binary classification, or apply it elementwise for multilabel classification. The outputs need not sum to one.
- **Softmax:** Use it for mutually exclusive classes. The shared denominator couples the outputs: increasing one logit decreases the other probabilities.

These functions do not guarantee calibration: predicted probabilities need not match observed frequencies. Training commonly uses binary cross-entropy with sigmoid and categorical cross-entropy with softmax.

## Properties

### Gradients
$$
dv(sigma(z), z) = sigma(z)(1 - sigma(z))
$$
The derivative is at most $1/4$ and approaches zero in both tails. For softmax, where $j$ also indexes classes:
$$
pdv(p_i, z_j) = cases(
    p_i (1 - p_i) & "if" i = j,
    -p_i p_j & "if" i != j,
)
$$
Small activation derivatives do not imply small gradients for every composed loss.

### Two-class equivalence
For two logits, the second class probability is:
$$
p_2 = frac(exp(z_2), exp(z_1) + exp(z_2)) = sigma(z_2 - z_1)
$$

### Numerical stability
Adding the same constant to every logit leaves softmax unchanged. Subtract the largest logit to avoid exponential overflow:
$$
m := max_(1 <= j <= k) z_j quad
p_i = frac(exp(z_i - m), sum_(j=1)^k exp(z_j - m))
$$
Small probabilities can still underflow. Floating-point outputs can reach zero or one, unlike the exact finite-logit values.

For training, use loss functions that accept logits directly. For log probabilities, use log-softmax rather than taking the logarithm of computed softmax probabilities.

## Example
With two logits $z_1 := 0$ and $z_2 := log(3)$:
$$
p_1 = frac(1, 1 + 3) = 1/4 quad
p_2 = frac(3, 1 + 3) = 3/4 = sigma(log(3))
$$
Adding $1000$ to both logits gives the same probabilities. Subtracting their maximum keeps the exponentials safe to evaluate.

# 03. References
- [Goodfellow, Bengio, and Courville, *Deep Learning*, §§6.2.2.2–6.2.2.3](https://www.deeplearningbook.org/contents/mlp.html).
- [[ReLU Family]] — SiLU uses the logistic sigmoid.
