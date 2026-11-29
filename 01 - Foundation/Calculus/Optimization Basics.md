---
tags: [Theory]
---

# 01. Overview

Minima and convexity used in model training. The theory behind how optimization works.

# 02. Theory

## Definition

Flatten parameters into $vb(Theta) in RR^d$. Training minimizes a scalar loss $cal(L)(vb(Theta))$.

| **Term** | **Meaning** |
| --- | --- |
| Local minimum | No nearby parameter vector has a smaller loss. |
| Global minimum | No parameter vector in the domain has a smaller loss. |
| Stationary point | Zero gradient, assuming differentiability. |

The stationarity condition is:
$$
grad cal(L) = vb(0)
$$
An interior differentiable local minimum is stationary. A stationary point can also be a maximum or a saddle point.

## Properties

### Convexity and curvature

A set $cal(C)$ is convex if, for all $vb(x), vb(y) in cal(C)$ and $t in [0,1]$:
$$
t vb(x) + (1-t) vb(y) in cal(C)
$$
A function $f$ on a convex domain is convex if:
$$
f(t vb(x) + (1-t) vb(y)) <= t f(vb(x)) + (1-t) f(vb(y))
$$
Every local minimum of a convex function is global. A strictly convex function has at most one minimum.
For differentiable convex $f$:
$$
f(vb(y)) >= f(vb(x)) + grad f(vb(x))^T (vb(y)-vb(x))
$$
For twice continuously differentiable $f$ on an open convex domain, convexity is equivalent to a positive semidefinite Hessian everywhere.
Positive semidefinite means, for every $vb(v)$:
$$
vb(v)^T vb(H) vb(v) >= 0
$$
Positive definite requires strict inequality for every nonzero $vb(v)$.
At a stationary point, a positive definite Hessian gives a strict local minimum.

### Stochastic gradients

For per-example losses $cal(L)_i$ and a uniformly sampled batch $cal(B) subset.eq {1, dots, n}$ of fixed positive size:
$$
cal(L) &:= 1/n sum_(i=1)^n cal(L)_i \
vb(g) &:= 1/abs(cal(B)) sum_(i in cal(B)) grad cal(L)_i \
EE[vb(g)] &= grad cal(L)
$$
The expectation holds at fixed parameters. A batch update can increase the full loss, even when its gradient estimate is unbiased.

# 03. References

- [[Derivatives & Gradients]]
- [Goodfellow, Bengio, and Courville, *Deep Learning*, §4.3](https://www.deeplearningbook.org/contents/numerical.html) and [§8.1](https://www.deeplearningbook.org/contents/optimization.html).
