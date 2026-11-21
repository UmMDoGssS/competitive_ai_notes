---
tags: [Theory]
---

# 01. Overview

Matrix decompositions for principal component analysis (PCA), low-rank approximation, covariance, and curvature.

# 02. Theory

## Definition

### Eigenvalues

For square $vb(A)$, an eigenvector $vb(v) != vb(0)$ and its eigenvalue $lambda$ satisfy:
$$
vb(A) vb(v) = lambda vb(v)
$$
A real symmetric matrix has an orthonormal eigenbasis:
$$
vb(A) &= vb(Q) vb(Lambda) vb(Q)^T \
vb(Q)^T vb(Q) &= vb(I)
$$
The columns of $vb(Q)$ are eigenvectors. The diagonal entries of $vb(Lambda)$ are their eigenvalues.
General square matrices can have complex eigenvalues or lack an eigenbasis.

### Singular value decomposition

For any real $vb(A) in RR^(m times d)$, let $q := min(m,d)$. A thin singular value decomposition (SVD) is:
$$
vb(A) &= vb(U) vb(Sigma) vb(V)^T \
vb(U)^T vb(U) &= vb(I)_q \
vb(V)^T vb(V) &= vb(I)_q
$$
The shapes are $vb(U): m times q$, $vb(Sigma): q times q$, and $vb(V): d times q$.
The diagonal matrix $vb(Sigma)$ contains singular values in descending order:
$$
sigma_1 >= dots >= sigma_q >= 0
$$
Columns $vb(u)_i$ and $vb(v)_i$ are left and right singular vectors, with:
$$
vb(A) vb(v)_i = sigma_i vb(u)_i
$$

## Properties

### Spectrum and conditioning

- The rank is the number of positive singular values. Numerical rank requires a tolerance.
- The eigenvalues of $vb(A)^T vb(A)$ are $sigma_1^2, dots, sigma_q^2$ and $d-q$ additional zeros.

For the Frobenius norm:
$$
norm(vb(A))^2 = sum_(i=1)^q sigma_i^2
$$
The spectral norm, a different matrix norm, equals $sigma_1$.
A real symmetric matrix is positive semidefinite exactly when all eigenvalues are nonnegative. Positive definite requires all eigenvalues to be positive.

For invertible square $vb(A)$, the spectral-norm condition number is:
$$
kappa_2 := sigma_1/sigma_q
$$
Large values indicate sensitivity in linear solves.

### Low-rank approximation

For $1 <= k <= q$, retain the first $k$ singular components:
$$
vb(A)_k &:= sum_(i=1)^k sigma_i vb(u)_i vb(v)_i^T \
norm(vb(A)-vb(A)_k)^2 &= sum_(i=k+1)^q sigma_i^2
$$
This minimizes the Frobenius error among matrices of rank at most $k$.

### PCA

Let $vb(X) in RR^(n times d)$ contain row samples, with every column centered and $n > 1$.
The principal directions are columns of $vb(V)$ in the SVD:
$$
vb(X) &= vb(U) vb(Sigma) vb(V)^T \
vb(C) &:= (vb(X)^T vb(X))/(n-1) \
lambda_i &= sigma_i^2/(n-1) \
vb(Z) &:= vb(X) vb(V)_k
$$
Here $vb(C)$ is the sample covariance matrix, and $vb(V)_k$ contains the first $k$ columns. Scores $vb(Z)$ have shape $n times k$.
Centering is required for this covariance interpretation. Feature scaling changes PCA.

## Example

This matrix has singular values $3$ and $1$:
$$
vb(A) := mat(delim: "[", 3,0; 0,1)
$$
Its rank-one approximation has Frobenius error $1$:
$$
vb(A)_1 = mat(delim: "[", 3,0; 0,0)
$$

# 03. References

- [[Vectors & Matrices]]
- [[Random Variables & Distributions]]
- [Goodfellow, Bengio, and Courville, *Deep Learning*, §§2.7–2.9](https://www.deeplearningbook.org/contents/linear_algebra.html) and [§5.3.1](https://www.deeplearningbook.org/contents/ml.html).
