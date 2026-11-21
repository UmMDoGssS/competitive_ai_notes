---
tags: [Theory]
---

# 01. Overview

Exponential and logarithm identities for likelihoods, probability normalization, and stable numerical calculations.

# 02. Theory

## Definition

The natural exponential $exp: RR -> (0,infinity)$ and natural logarithm $log: (0,infinity) -> RR$ are inverses:
$$
log(exp(a)) &= a \
exp(log(x)) &= x
$$
All logarithms below are natural. Let $a,b in RR$ and $x,y > 0$.

## Properties

### Identities and monotonicity

$$
exp(a+b) &= exp(a) exp(b) \
exp(-a) &= 1/exp(a) \
log(x y) &= log(x) + log(y) \
log(x/y) &= log(x) - log(y) \
log(x^a) &= a log(x)
$$
For a base $b > 0$, $b != 1$:
$$
log_b(x) = log(x)/log(b)
$$
Both functions are strictly increasing. Taking the logarithm of a positive objective preserves its minimizers and maximizers.

Products become sums, not sums of inputs. In general:
$$
log(sum_i x_i) != sum_i log(x_i)
$$
For a positive random variable $x$ with finite expectations, concavity gives:
$$
EE[log(x)] <= log(EE[x])
$$

### Log-sum-exp

For finite logits $vb(z) in RR^d$, with $d >= 1$, let $i$ index scalar logit components:
$$
m &:= max_i vb(z)_i \
s(vb(z)) &:= log(sum_(i=1)^d exp(vb(z)_i)) = m + log(sum_(i=1)^d exp(vb(z)_i-m))
$$
Subtracting the maximum prevents overflow in the exponentials. Useful bounds are:
$$
m <= s(vb(z)) <= m + log(d)
$$
For any scalar $a$, with $vb(1)$ the all-ones vector:
$$
s(vb(z) + a vb(1)) = a + s(vb(z))
$$

### Numerical cautions

- Keep products of many probabilities in log space as sums of log-probabilities to reduce underflow.
- Compute log-probabilities directly from logits. Taking a logarithm after a probability rounds to zero loses information.
- Near zero, use stable library functions such as `log1p(x)` for $log(1+x)$ and `expm1(x)` for $exp(x)-1$.
- Over the reals, $log(0)$ is undefined, with limit $-infinity$ as the input approaches zero from above.

## Example

$$
vb(z) &:= vec(delim: "[", 1000,1001) \
s(vb(z)) &= 1001 + log(1 + exp(-1)) approx 1001.3133
$$
Direct exponentiation overflows in standard 64-bit floating-point arithmetic. The shifted expression stays finite.

# 03. References

- [[Sigmoid & Softmax]]
- [[Likelihood & Estimation]]
- [Goodfellow, Bengio, and Courville, *Deep Learning*, §4.1](https://www.deeplearningbook.org/contents/numerical.html).
