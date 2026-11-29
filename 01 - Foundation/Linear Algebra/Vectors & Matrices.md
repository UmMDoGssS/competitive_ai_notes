---
tags: [Theory]
---

# 01. Overview

Shape rules and geometry for linear layers, feature vectors, and batched computation.

# 02. Theory

## Definition

Vectors are columns. Let $vb(x), vb(y) in RR^d$, $vb(A) in RR^(m times d)$, and $vb(B) in RR^(d times k)$. Indices start at one.
A single index selects a vector component. Two indices select a matrix entry by row and column.

| **Operation** | **Definition** | **Output shape** |
| --- | --- | --- |
| Dot product | $vb(x)^T vb(y) = sum_(i=1)^d vb(x)_i vb(y)_i$ | Scalar |
| Matrix-vector product | $(vb(A) vb(x))_i = sum_(j=1)^d vb(A)_(i,j) vb(x)_j$ | $m times 1$ |
| Matrix product | $(vb(A) vb(B))_(i,j) = sum_(r=1)^d vb(A)_(i,r) vb(B)_(r,j)$ | $m times k$ |
| Outer product | $(vb(x) vb(y)^T)_(i,j) = vb(x)_i vb(y)_j$ | $d times d$ |

Addition requires matching shapes. Elementwise multiplication differs from matrix multiplication. Broadcasting is a library rule, not a matrix identity.

## Properties

### Algebra and shape checks

Transpose reverses products:
$$
(vb(A) vb(B))^T = vb(B)^T vb(A)^T
$$
- Matrix multiplication is associative and distributive, but generally not commutative.
- The identity matrix leaves vectors unchanged. An inverse exists only for a square, full-rank matrix.
- Solve $vb(A) vb(x) = vb(b)$ numerically instead of explicitly computing an inverse.
$$
vb(I) vb(x) = vb(x)
$$

For $n$ samples stored as rows, $vb(X) in RR^(n times d)$ and $vb(W) in RR^(m times d)$ give:
$$
vb(Y) := vb(X) vb(W)^T in RR^(n times m)
$$
A linear layer adds the same bias vector $vb(b) in RR^m$ to every output row.

### Norms and projections

$$
norm(vb(x)) &= sqrt(sum_(i=1)^d vb(x)_i^2) \
norm(vb(x))_1 &:= sum_(i=1)^d abs(vb(x)_i) \
norm(vb(A)) &= sqrt(sum_(i=1)^m sum_(j=1)^d vb(A)_(i,j)^2)
$$
The defaults are the Euclidean vector norm and Frobenius matrix norm. For nonzero vectors:
$$
cos(theta) &= frac(vb(x)^T vb(y), norm(vb(x)) norm(vb(y))) \
vb(p) &:= frac(vb(y)^T vb(x), vb(y)^T vb(y)) vb(y)
$$
Here $theta$ is their angle, and $vb(p)$ projects $vb(x)$ onto the line through $vb(y)$. Orthogonal vectors have zero dot product.

### Span and rank

- The span of a collection of vectors contains all their linear combinations.
- Vectors are linearly independent if no vector is a linear combination of the others.
- Rank is the number of independent columns, equal to the number of independent rows.
- Full column rank means $vb(A) vb(x) = vb(0)$ has only the zero solution.
$$
op("rank")(vb(A)) <= min(m, d)
$$

## Example

$$
vb(A) &:= mat(delim: "[", 1, 2; 3, 4) \
vb(x) &:= vec(delim: "[", 1, 2) \
vb(A) vb(x) &= vec(delim: "[", 5, 11) \
norm(vb(x)) &= sqrt(5)
$$

# 03. References

- [Goodfellow, Bengio, and Courville, *Deep Learning*, Chapter 2](https://www.deeplearningbook.org/contents/linear_algebra.html).
