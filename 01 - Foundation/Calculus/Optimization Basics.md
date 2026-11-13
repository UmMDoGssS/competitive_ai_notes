---
tags: [Theory]
---

# 01. Overview
Minima, convexity, and gradient updates used in model training. This note covers unconstrained optimization, not optimizer APIs.

# 02. Theory

## Definition
Flatten parameters into $vb(Theta) in RR^d$. Training minimizes a scalar loss $cal(L)(vb(Theta))$.

| Term | Meaning |
| --- | --- |
| Local minimum | No nearby parameter vector has a smaller loss. |
| Global minimum | No parameter vector in the domain has a smaller loss. |
| Stationary point | $grad cal(L) = vb(0)$, assuming differentiability. |

An interior differentiable local minimum is stationary. A stationary point can also be a maximum or a saddle point.

## Properties

### Convexity and curvature
A set $cal(C)$ is convex if $t vb(x) + (1-t) vb(y) in cal(C)$ for all $vb(x), vb(y) in cal(C)$ and $t in [0,1]$.
A function $f$ on a convex domain is convex if:
$$
f(t vb(x) + (1-t) vb(y)) <= t f(vb(x)) + (1-t) f(vb(y))
$$
- Every local minimum of a convex function is global. A strictly convex function has at most one minimum.
- For differentiable convex $f$, $f(vb(y)) >= f(vb(x)) + grad f(vb(x))^T (vb(y)-vb(x))$.
- For twice continuously differentiable $f$ on an open convex domain, convexity is equivalent to a positive semidefinite Hessian everywhere.
- Positive semidefinite means $vb(v)^T vb(H) vb(v) >= 0$ for every $vb(v)$. Positive definite requires strict inequality for every nonzero $vb(v)$.
- At a stationary point, a positive definite Hessian gives a strict local minimum.

### Gradient descent
For learning rate $eta > 0$ and iteration index $k$:
$$
vb(Theta)_(k+1) <- vb(Theta)_k - eta grad cal(L)(vb(Theta)_k)
$$
The negative gradient is the steepest local descent direction under the Euclidean norm. A finite step can still increase the loss.

If the gradient is globally Lipschitz with constant $beta > 0$:
$$
norm(grad cal(L)(vb(x)) - grad cal(L)(vb(y))) <= beta norm(vb(x)-vb(y))
$$
Then $0 < eta < 2/beta$ guarantees a loss decrease at nonstationary points for full-gradient updates. This does not guarantee a global minimum.

### Stochastic gradients
For per-example losses $cal(L)_i$ and a uniformly sampled batch $cal(B) subset.eq {1, dots, n}$ of fixed positive size:
$$
cal(L) := 1/n sum_(i=1)^n cal(L)_i quad
vb(g) := 1/abs(cal(B)) sum_(i in cal(B)) grad cal(L)_i quad
"Expectation"[vb(g)] = grad cal(L)
$$
The expectation holds at fixed parameters. A batch update can increase the full loss, even when its gradient estimate is unbiased.

## Example
For $cal(L)(w) := w^2$, start at $w := 1$. With $eta := 0.25$, the update gives $w <- 0.5$ and loss $0.25$.
With $eta := 1.5$, the same starting point gives $w <- -2$ and loss $4$. The gradient is correct in both cases.

# 03. References
- [[Derivatives & Gradients]]
- [Goodfellow, Bengio, and Courville, *Deep Learning*, §4.3](https://www.deeplearningbook.org/contents/numerical.html) and [§8.1](https://www.deeplearningbook.org/contents/optimization.html).
