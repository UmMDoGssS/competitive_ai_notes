---
tags: [Theory]
---

# 01. Overview
Probability distributions and summary statistics used to describe data, noise, and model outputs.

# 02. Theory

## Definition
Let $x$ and $y$ be scalar random variables, with possible values $t$ and $u$. Use $P(t)$ as shorthand for $P(x=t)$ in the discrete case. For a continuous variable with a density, write that density as $p(t)$.

**Discrete: probability mass function (PMF)**
$$
P(t) &= P(x=t) \
sum_t P(t) &= 1 \
EE[g(x)] &:= sum_t g(t) P(t)
$$

**Continuous: probability density function (PDF)**
$$
p(t) &>= 0 \
integral_(-infinity)^infinity p(t) dif t &= 1 \
EE[g(x)] &:= integral_(-infinity)^infinity g(t) p(t) dif t
$$
A density can exceed one. For a variable with a density, $P(x=t) = 0$ and interval probabilities are integrals.

**Cumulative distribution function (CDF)**
$$
f(t) := P(x <= t)
$$
For a variable with a density:
$$
f(t) = integral_(-infinity)^t p(u) dif u
$$

## Properties

### Moments
Assume the required expectations exist. Define:
$$
mu_x &:= EE[x] \
mu_y &:= EE[y]
$$
$$
"Var"(x) &:= EE[(x-mu_x)^2] = EE[x^2] - mu_x^2 \
"Cov"(x,y) &:= EE[(x-mu_x)(y-mu_y)] \
"Corr"(x,y) &:= frac("Cov"(x,y), sqrt("Var"(x) "Var"(y)))
$$
Correlation requires positive variances. For constants $a$ and $b$:
$$
EE[a x + b y] &= a mu_x + b mu_y \
"Var"(a x + b) &= a^2 "Var"(x) \
"Var"(x+y) &= "Var"(x) + "Var"(y) + 2 "Cov"(x,y)
$$
Independence implies zero covariance when second moments exist. Zero covariance does not generally imply independence.

For a random vector $vb(x) in RR^d$, the mean and covariance matrix are:
$$
vb(mu) &:= EE[vb(x)] \
vb(Sigma) &:= EE[(vb(x)-vb(mu))(vb(x)-vb(mu))^T] in RR^(d times d)
$$
The diagonal contains variances. Off-diagonal entries contain covariances.

### Common distributions
The mass or density is zero outside the stated support. Let $0 < theta < 1$, $a < b$, and $sigma > 0$.

**Bernoulli**
$$
P(1) &= theta \
P(0) &= 1-theta \
EE[x] &= theta \
"Var"(x) &= theta(1-theta)
$$

**Categorical**, with $j=1,dots,k$ and $pi_j >= 0$:
$$
P(j) &= pi_j \
sum_(j=1)^k pi_j &= 1
$$
The mean and variance depend on label encoding.

**Binomial:** $n$ independent Bernoulli trials, with $t=0,dots,n$.
$$
P(t) &= binom(n,t) theta^t (1-theta)^(n-t) \
EE[x] &= n theta \
"Var"(x) &= n theta(1-theta)
$$

**Uniform** on $[a,b]$:
$$
p(t) &= 1/(b-a) \
EE[x] &= (a+b)/2 \
"Var"(x) &= (b-a)^2/12
$$

**Gaussian**, with $t in RR$:
$$
p(t) &= frac(1,sqrt(2 pi) sigma) exp(-frac((t-mu)^2,2 sigma^2)) \
EE[x] &= mu \
"Var"(x) &= sigma^2
$$

Bernoulli and binomial also allow $theta=0$ or $theta=1$ as degenerate cases.

## Example
A Bernoulli variable with $theta := 0.2$ has mean $0.2$ and variance $0.16$.
For $x$ uniform on $[-1,1]$ and $y := x^2$, the covariance is zero by symmetry, but $y$ depends on $x$.

# 03. References
- [[Probability & Bayes Rule]]
- [Goodfellow, Bengio, and Courville, *Deep Learning*, §§3.3, 3.9–3.10](https://www.deeplearningbook.org/contents/prob.html).
