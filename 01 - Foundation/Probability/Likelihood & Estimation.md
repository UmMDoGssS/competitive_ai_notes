---
tags: [Theory]
---

# 01. Overview
How sample statistics estimate population quantities, and how probability models define training objectives.

# 02. Theory

## Definition
A population is the distribution of interest. A sample contains observed draws. An estimator is a function of a random sample. Its observed value is an estimate.

Let $cal(D) := (x_i)_(i=1)^n$ contain independent, identically distributed observations. Let $vb(Theta)$ denote model parameters.
$$
l(vb(Theta)) := product_(i=1)^n p(x_i | vb(Theta)) quad
cal(L)_"nll"(vb(Theta)) := -sum_(i=1)^n log p(x_i | vb(Theta))
$$
The likelihood $l$ varies parameters while holding data fixed. It is not a probability distribution over parameters.
NLL means negative log-likelihood. Use densities for continuous observations and natural logarithms throughout this note.

## Properties

### Sample estimates
For population mean $mu$ and finite variance $sigma^2$:
$$
hat(mu) := 1/n sum_(i=1)^n x_i quad
s^2 := frac(1,n-1) sum_(i=1)^n (x_i-hat(mu))^2 quad
"Var"(hat(mu)) = sigma^2/n
$$
The sample mean and $s^2$ are unbiased under these assumptions, with $n > 1$ for $s^2$.
Unbiasedness means the estimator's expectation equals the target. It does not guarantee a small error on one sample.

### Maximum likelihood and MAP
Maximum likelihood estimation (MLE) maximizes likelihood, equivalently minimizing NLL:
$$
hat(vb(Theta))_"mle" in op("argmin")_(vb(Theta)) cal(L)_"nll"(vb(Theta))
$$
Maximum a posteriori (MAP) estimation also uses a prior density or mass $p(vb(Theta))$:
$$
hat(vb(Theta))_"map" in op("argmin")_(vb(Theta)) [cal(L)_"nll"(vb(Theta)) - log p(vb(Theta))]
$$
The posterior is proportional to likelihood times prior. A MAP estimate is a posterior mode, not a posterior mean.
An isotropic zero-mean Gaussian prior on weights gives a squared-norm penalty on those weights, up to an additive constant.

### Connections to ML losses
- For supervised learning, replace each likelihood factor with $p(y_i | vb(x)_i, vb(Theta))$.
- Gaussian observation noise with fixed shared variance gives squared-error minimization.
- Bernoulli and categorical likelihoods give binary and categorical cross-entropy.
- Summed and mean NLL have the same minimizers without other terms. Averaging NLL changes its scale relative to a fixed regularization penalty.
- Independence justifies the product likelihood. Correlated observations require a joint model.

## Example
For an observed sequence of eight successes and two failures, a Bernoulli likelihood is:
$$
l(theta) = theta^8 (1-theta)^2 quad
hat(theta)_"mle" = 8/10 = 0.8
$$

# 03. References
- [[Random Variables & Distributions]]
- [Goodfellow, Bengio, and Courville, *Deep Learning*, §§5.4–5.6](https://www.deeplearningbook.org/contents/ml.html).
