---
tags: [Theory]
---

# 01. Overview
Discrete uncertainty, cross-entropy, and Kullback–Leibler (KL) divergence. These quantities connect probability distributions to classification losses.

# 02. Theory

## Definition
Let $vb(p), vb(q) in RR^c$ describe distributions over the same $c$ outcomes. Their entries are nonnegative and each vector sums to one.
Here $i$ indexes outcomes.
Use natural logarithms, so units are nats. Base-two logarithms give bits.

**Self-information:** surprise of outcome $i$, for $vb(p)_i > 0$.
$$
s(i) := -log(vb(p)_i)
$$

**Shannon entropy:** expected self-information under $vb(p)$.
$$
H(vb(p)) := -sum_(i=1)^c vb(p)_i log(vb(p)_i)
$$

**Cross-entropy:** expected surprise when $vb(q)$ describes data from $vb(p)$.
$$
H(vb(p),vb(q)) := -sum_(i=1)^c vb(p)_i log(vb(q)_i)
$$

**KL divergence:** excess expected surprise from using $vb(q)$.
$$
"KL"(vb(p),vb(q)) := sum_(i=1)^c vb(p)_i log(vb(p)_i/vb(q)_i)
$$

Terms with $vb(p)_i = 0$ contribute zero, including $0 log(0)$. If $vb(p)_i > 0$ but $vb(q)_i = 0$, cross-entropy and KL divergence are infinite.

## Properties
$$
H(vb(p),vb(q)) &= H(vb(p)) + "KL"(vb(p),vb(q)) \
0 &<= H(vb(p)) <= log(c) \
"KL"(vb(p),vb(q)) &>= 0
$$
- A point mass gives zero entropy. The uniform distribution gives the maximum.
- KL divergence equals zero exactly when $vb(p) = vb(q)$.
- KL divergence is generally asymmetric and does not satisfy the triangle inequality. It is not a distance metric.
- For fixed $vb(p)$, minimizing cross-entropy is equivalent to minimizing this direction of KL divergence.
- These definitions and entropy bounds are discrete. Do not apply the bounds to probability densities.

### Classification connection
For a one-hot target $vb(p)$ with true class $y$:
$$
H(vb(p),vb(q)) = -log(vb(q)_y)
$$
For binary targets $y in {0,1}$ and predicted probability $q in (0,1)$ of class one:
$$
cal(L)(y,q) := -y log(q) - (1-y) log(1-q)
$$
Let $vb(Q) in RR^(n times c)$ hold predictions for $n$ samples, with samples as rows and classes as columns.
The entry $vb(Q)_(i,j)$ is sample $i$'s predicted probability of class $j$, and $y_i$ is its true class.
Mean multiclass cross-entropy is:
$$
cal(L) := -1/n sum_(i=1)^n log(vb(Q)_(i,y_i))
$$
With conditionally independent labels, the summed loss is the negative conditional log-likelihood. Averaging only rescales it.

## Example
For the distributions:
$$
vb(p) &:= vec(delim: "[", 0.5,0.5) \
vb(q) &:= vec(delim: "[", 0.75,0.25)
$$
The entropy, cross-entropy, and divergence are:
$$
H(vb(p)) &= log(2) approx 0.693 \
H(vb(p),vb(q)) &= 1/2 log(16/3) approx 0.837 \
"KL"(vb(p),vb(q)) &= 1/2 log(4/3) approx 0.144
$$

# 03. References
- [[Random Variables & Distributions]]
- [[Likelihood & Estimation]]
- [Goodfellow, Bengio, and Courville, *Deep Learning*, §3.13](https://www.deeplearningbook.org/contents/prob.html).
