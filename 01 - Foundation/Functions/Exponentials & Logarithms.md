---
tags: [Theory]
---

# 01. Overview
Exponential and logarithm identities for likelihoods, probability normalization, and stable numerical calculations.

# 02. Theory

## Definition
The natural exponential $exp: RR -> (0,infinity)$ and natural logarithm $log: (0,infinity) -> RR$ are inverses:
$$
log(exp(a)) = a quad exp(log(x)) = x
$$
All logarithms below are natural. Let $a,b in RR$ and $x,y > 0$.

## Properties

### Identities and monotonicity
| Identity | Formula |
| --- | --- |
| Exponential of a sum | $exp(a+b) = exp(a) exp(b)$ |
| Negative exponent | $exp(-a) = 1/exp(a)$ |
| Logarithm of a product | $log(x y) = log(x) + log(y)$ |
| Logarithm of a ratio | $log(x/y) = log(x) - log(y)$ |
| Logarithm of a power | $log(x^a) = a log(x)$ |
| Change of base | $log_b(x) = log(x)/log(b)$ for $b > 0$, $b != 1$ |

- Both functions are strictly increasing. Taking the logarithm of a positive objective preserves its minimizers and maximizers.
- $log(sum_i x_i) != sum_i log(x_i)$ in general. Products become sums, not sums of inputs.
- For a positive random variable $x$ with finite expectations, concavity gives $"Expectation"[log(x)] <= log("Expectation"[x])$.

### Log-sum-exp
For finite logits $vb(z) in RR^d$, with $d >= 1$, define $m := max_i z_i$:
$$
s(vb(z)) := log(sum_(i=1)^d exp(z_i)) = m + log(sum_(i=1)^d exp(z_i-m))
$$
Subtracting the maximum prevents overflow in the exponentials. Useful bounds are:
$$
m <= s(vb(z)) <= m + log(d)
$$
For any scalar $a$, $s(vb(z) + a vb(1)) = a + s(vb(z))$, where $vb(1)$ is the all-ones vector.

### Numerical cautions
- Keep products of many probabilities in log space as sums of log-probabilities to reduce underflow.
- Compute log-probabilities directly from logits. Taking a logarithm after a probability rounds to zero loses information.
- Near zero, use stable library functions such as `log1p(x)` for $log(1+x)$ and `expm1(x)` for $exp(x)-1$.
- Over the reals, $log(0)$ is undefined, with limit $-infinity$ as the input approaches zero from above.

## Example
For $vb(z) := vec(delim: "[", 1000,1001)$:
$$
s(vb(z)) = 1001 + log(1 + exp(-1)) approx 1001.3133
$$
Direct exponentiation overflows in standard 64-bit floating-point arithmetic. The shifted expression stays finite.

# 03. References
- [[Sigmoid & Softmax]]
- [[Likelihood & Estimation]]
- [Goodfellow, Bengio, and Courville, *Deep Learning*, §4.1](https://www.deeplearningbook.org/contents/numerical.html).
