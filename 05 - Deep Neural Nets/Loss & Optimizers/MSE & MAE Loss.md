---
tags: [Method]
---

# 01. Overview

Mean squared error (MSE) and mean absolute error (MAE) are regression losses. MSE squares each prediction error, while MAE takes its absolute value. Squaring gives large errors more influence relative to small errors.

# 02. Theory

## Objectives

Train the model to minimize the mean squared or absolute difference between predictions and targets. Opposite-signed errors cannot cancel because each term is nonnegative.

## Foundation

Let $m$ be the output width and $abs(cal(B))$ the batch size. Both are positive integers.
Individual vectors are columns. A batch stores samples as rows, as in [[Vectors & Matrices]].

| **Object**   | **Space**                  | **Meaning**             |
| ------------ | -------------------------- | ----------------------- |
| $vb(hat(y))$ | $RR^m$                     | Predicted output vector |
| $vb(y)$      | $RR^m$                     | Target output vector    |
| $vb(hat(Y))$ | $RR^(abs(cal(B)) times m)$ | Predicted output batch  |
| $vb(Y)$      | $RR^(abs(cal(B)) times m)$ | Target output batch     |

A residual is a prediction minus its target. Let $vb(r) := vb(hat(y)) - vb(y)$ for one sample.
For a batch, let $vb(R) := vb(hat(Y)) - vb(Y)$.

## Formula

### MSE

For one sample and for a batch, respectively:
$$
cal(L)_"mse" (vb(hat(y)), vb(y)) &:= 1/m sum_(j=1)^m vb(r)_j^2 \
cal(L)_"mse" (vb(hat(Y)), vb(Y)) &:= 1/(abs(cal(B)) m) sum_(i=1)^abs(cal(B)) sum_(j=1)^m vb(R)_(i,j)^2
$$
The partial derivative with respect to each prediction is twice its residual divided by the number of elements in the mean:
$$
pdv(cal(L)_"mse", vb(hat(y))_j) &= 2/m vb(r)_j \
pdv(cal(L)_"mse", vb(hat(Y))_(i,j)) &= 2/(abs(cal(B)) m) vb(R)_(i,j)
$$

### MAE

For one sample and for a batch, respectively:
$$
cal(L)_"mae" (vb(hat(y)), vb(y)) &:= 1/m sum_(j=1)^m abs(vb(r)_j) \
cal(L)_"mae" (vb(hat(Y)), vb(Y)) &:= 1/(abs(cal(B)) m) sum_(i=1)^abs(cal(B)) sum_(j=1)^m abs(vb(R)_(i,j))
$$
For each nonzero residual, the partial derivative is its sign divided by the number of elements in the mean:
$$
pdv(cal(L)_"mae", vb(hat(y))_j) &= 1/m op("sign")(vb(r)_j) \
pdv(cal(L)_"mae", vb(hat(Y))_(i,j)) &= 1/(abs(cal(B)) m) op("sign")(vb(R)_(i,j))
$$
At each zero residual, the partial derivative is undefined. PyTorch uses the zero subgradient for that component during backpropagation.

# 03. Practical

## Example

```py
import torch
from torch import nn

pred = torch.tensor([[1.0, 3.0], [4.0, 0.0]], requires_grad=True)
target = torch.tensor([[1.0, 1.0], [3.0, 2.0]])

for name, criterion in (("MSE", nn.MSELoss()), ("MAE", nn.L1Loss())):
    loss = criterion(pred, target)
    (grad,) = torch.autograd.grad(loss, pred)
    print(f"{name}: {loss.item()}, gradient: {grad.tolist()}")
```

Expected output:

```text
MSE: 2.25, gradient: [[0.0, 1.0], [0.5, -1.0]]
MAE: 1.25, gradient: [[0.0, 0.25], [0.25, -0.25]]
```

## Limitations

- Large residuals can dominate MSE and its gradient. Check large errors for mislabeled targets before changing the loss.
- MAE's gradient magnitude is the same for all nonzero residuals under a fixed reduction and element count. A small nonzero error does not get a smaller gradient than a large one.
- Neither loss compensates for differences in output units or scales. With multiple outputs, inspect per-output validation errors as well as the overall loss.

## Parameters

### Library defaults

This default applies to both PyTorch `nn.MSELoss` and `nn.L1Loss`.

| **Parameter** | **Effect**                                                                                                          | **Library default** |
| ------------- | ------------------------------------------------------------------------------------------------------------------- | ------------------- |
| `reduction`   | `"mean"`: mean over all elements. `"sum"`: sum over all elements. `"none"`: elementwise losses with the input shape. | `"mean"`            |

### Common parameters

| **Parameter** | **Starting point**                       | **When to change it**                                               |
| ------------- | ---------------------------------------- | ------------------------------------------------------------------- |
| `reduction`   | `"mean"` for a scalar training loss.     | Use `"none"` to inspect validation errors separately for each output. |

# 04. References

- [[Vectors & Matrices]] and [[Derivatives & Gradients]]
- PyTorch API: [MSELoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.MSELoss.html) and [L1Loss](https://docs.pytorch.org/docs/stable/generated/torch.nn.L1Loss.html)
- [PyTorch autograd: Gradients for non-differentiable functions](https://docs.pytorch.org/docs/stable/notes/autograd.html#gradients-for-non-differentiable-functions)
