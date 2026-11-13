---
tags: [Theory]
---

# 01. Overview
Derivative rules, shapes, and local approximations used in backpropagation and optimization.

# 02. Theory

## Definition
Let $vb(x) in RR^d$, $f: RR^d -> RR$, and $g: RR^d -> RR^m$. Assume differentiability where derivatives are used.

| Object | Definition | Shape |
| --- | --- | --- |
| Gradient | $grad f(vb(x)) := vec(delim: "[", pdv(f, x_1), dots, pdv(f, x_d))$ | $d times 1$ |
| Jacobian | $vb(J)_(i,j) := pdv(g(vb(x))_i, x_j)$ | $m times d$ |
| Hessian | $vb(H)_(i,j) := pdv(pdv(f, x_i), x_j)$ | $d times d$ |

A partial derivative varies one coordinate while holding the others fixed. A gradient collects all partial derivatives of a scalar function.

## Properties

### Scalar rules
For scalar $z$ and constant $a$:
$$
dv(z^a, z) = a z^(a-1) quad
dv(exp(z), z) = exp(z) quad
dv(log(z), z) = 1/z
$$
The logarithm rule requires $z > 0$. The power rule applies where the real-valued power is differentiable.
$$
dv((u(z) v(z)), z) = dv(u, z) v(z) + u(z) dv(v, z) quad
dv(u(v(z)), z) = dv(u, v) dv(v, z)
$$

### Chain rule and backpropagation
For a scalar function $h$ of $vb(y) := g(vb(x))$:
$$
grad_(vb(x)) h(g(vb(x))) = vb(J)^T grad_(vb(y)) h(vb(y))
$$
Backpropagation applies this rule repeatedly. Contributions from multiple paths add. A vector output has a Jacobian, not a single gradient.

### Useful gradients
For constant $vb(a) in RR^d$, $vb(X) in RR^(n times d)$, and $vb(y) in RR^n$:
$$
grad_(vb(x)) (vb(a)^T vb(x)) = vb(a) quad
grad_(vb(x)) norm(vb(x))^2 = 2 vb(x)
$$
$$
cal(L)(vb(w)) := norm(vb(X) vb(w) - vb(y))^2 quad
grad_(vb(w)) cal(L) = 2 vb(X)^T (vb(X) vb(w) - vb(y))
$$

### Local approximations
For a unit direction $vb(v)$, the directional derivative is $grad f(vb(x))^T vb(v)$.
If $f$ has continuous second derivatives, its Hessian is symmetric. For a small displacement $vb(h)$:
$$
f(vb(x) + vb(h)) approx f(vb(x)) + grad f(vb(x))^T vb(h) + 1/2 vb(h)^T vb(H)(vb(x)) vb(h)
$$
The gradient gives first-order change. The Hessian describes curvature. A zero gradient alone does not identify a minimum.

## Example
For $cal(L)(w) := (2w - 3)^2$, the chain rule gives $dv(cal(L), w) = 4(2w - 3)$. At $w := 1$, the derivative is $-4$.

# 03. References
- [[Vectors & Matrices]]
- [Goodfellow, Bengio, and Courville, *Deep Learning*, §4.3](https://www.deeplearningbook.org/contents/numerical.html).
