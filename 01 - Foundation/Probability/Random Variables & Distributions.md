---
tags: [Theory]
---

# 01. Overview
Probability distributions and summary statistics used to describe data, noise, and model outputs.

# 02. Theory

## Definition
Let $x$ and $y$ be scalar random variables, with possible values $t$ and $u$. Here $p(t)$ denotes a probability mass or density.

| Object | Discrete variable | Continuous variable with a density |
| --- | --- | --- |
| PMF / PDF | $p(t) = p(x=t)$, $sum_t p(t) = 1$ | $p(t) >= 0$, $integral_(-infinity)^infinity p(t) dif t = 1$ |
| CDF | $f(t) := p(x <= t)$ | $f(t) = integral_(-infinity)^t p(u) dif u$ |
| Expectation | $"Expectation"[g(x)] := sum_t g(t) p(t)$ | $"Expectation"[g(x)] := integral_(-infinity)^infinity g(t) p(t) dif t$ |

PMF means probability mass function, PDF means probability density function, and CDF means cumulative distribution function.
A density can exceed one. For a variable with a density, $p(x=t) = 0$ and interval probabilities are integrals.

## Properties

### Moments
Assume the required expectations exist. Let $mu_x := "Expectation"[x]$ and $mu_y := "Expectation"[y]$.
$$
"Var"(x) := "Expectation"[(x-mu_x)^2] = "Expectation"[x^2] - mu_x^2
$$
$$
"Cov"(x,y) := "Expectation"[(x-mu_x)(y-mu_y)] quad
"Corr"(x,y) := frac("Cov"(x,y), sqrt("Var"(x) "Var"(y)))
$$
Correlation requires positive variances. For constants $a$ and $b$:
$$
"Expectation"[a x + b y] = a mu_x + b mu_y quad
"Var"(a x + b) = a^2 "Var"(x)
$$
$$
"Var"(x+y) = "Var"(x) + "Var"(y) + 2 "Cov"(x,y)
$$
Independence implies zero covariance when second moments exist. Zero covariance does not generally imply independence.

For a random vector $vb(x) in RR^d$, its mean is $vb(mu) := "Expectation"[vb(x)]$ and its covariance matrix is:
$$
vb(Sigma) := "Expectation"[(vb(x)-vb(mu))(vb(x)-vb(mu))^T] in RR^(d times d)
$$
The diagonal contains variances. Off-diagonal entries contain covariances.

### Common distributions
The mass or density is zero outside the stated support. Let $0 < theta < 1$, $a < b$, and $sigma > 0$.

| Distribution | Mass or density on its support | Mean | Variance |
| --- | --- | --- | --- |
| Bernoulli | $p(1)=theta$, $p(0)=1-theta$ | $theta$ | $theta(1-theta)$ |
| Categorical | $p(j)=pi_j$, $j=1,dots,k$, $pi_j >= 0$, $sum_j pi_j=1$ | Depends on label encoding | Depends on label encoding |
| Binomial, $n$ independent Bernoulli trials | $p(t)=binom(n,t) theta^t (1-theta)^(n-t)$, $t=0,dots,n$ | $n theta$ | $n theta(1-theta)$ |
| Uniform on $[a,b]$ | $p(t)=1/(b-a)$ | $(a+b)/2$ | $(b-a)^2/12$ |
| Gaussian | $p(t)=frac(1,sqrt(2 pi) sigma) exp(-frac((t-mu)^2,2 sigma^2))$, $t in RR$ | $mu$ | $sigma^2$ |

Bernoulli and binomial also allow $theta=0$ or $theta=1$ as degenerate cases.

## Example
A Bernoulli variable with $theta := 0.2$ has mean $0.2$ and variance $0.16$.
For $x$ uniform on $[-1,1]$ and $y := x^2$, the covariance is zero by symmetry, but $y$ depends on $x$.

# 03. References
- [[Probability & Bayes Rule]]
- [Goodfellow, Bengio, and Courville, *Deep Learning*, §§3.3, 3.9–3.10](https://www.deeplearningbook.org/contents/prob.html).
